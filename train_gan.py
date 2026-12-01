"""Train the SR GAN: Stage A (L1) and Stage B (adversarial), x8 or x16.

Stage A:
  python train_gan.py --stage A --scale 8 --data /content/prepared \\
      --ckpt_dir /content/drive/MyDrive/avai/ckpt/gan_l1_x8

Stage B:
  python train_gan.py --stage B --scale 8 --data /content/prepared \\
      --init /content/drive/MyDrive/avai/ckpt/gan_l1_x8/stageA_x8_seed0_best.pt \\
      --ckpt_dir /content/drive/MyDrive/avai/ckpt/gan_x8

x16:
  python train_gan.py --stage A --scale 16 --data /content/prepared \\
      --init .../gan_l1_x8/stageA_x8_seed0_best.pt \\
      --ckpt_dir .../gan_l1_x16
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

from data import VAL_IDS, Layout, SubImagePairs
from degrade import crop_hr, load_png, to_uint8
from metrics import LPIPS, psnr, rgb_to_y
from methods.gan_models import Discriminator, Generator, VGGLoss

# Stage B loss weights
W_VGG = 1.0
W_L1 = 0.01
W_ADV = 0.005
PSNR_TOL = 1.5  # keep Stage B within this of Stage A PSNR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    seed = torch.initial_seed() % (2**31 - 1)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def _amp_scaler(device):
    if GradScaler.__module__.startswith("torch.amp"):
        return GradScaler("cuda", enabled=device.type == "cuda")
    return GradScaler(enabled=device.type == "cuda")


def _amp_ctx(device):
    if autocast.__module__.startswith("torch.amp"):
        return autocast("cuda", enabled=device.type == "cuda")
    return autocast(enabled=device.type == "cuda")


def latest_ckpt(ckpt_dir, stage="A"):
    tag = "stageA" if stage == "A" else "stageB"
    paths = sorted(glob.glob(os.path.join(ckpt_dir, f"{tag}_*_iter*.pt")))
    return paths[-1] if paths else None


def load_ckpt_blob(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_g_weights(g, blob, label="G"):
    """Load G with strict=False so ×8→×16 can leave the new upsampler random."""
    state = blob["g"] if isinstance(blob, dict) and "g" in blob else blob
    missing, unexpected = g.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"{label} load strict=False: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  missing (first 8):", list(missing)[:8])
        if unexpected:
            print("  unexpected (first 8):", list(unexpected)[:8])
    return missing, unexpected


@torch.no_grad()
def validate_psnr(g, data_root, scale, device, max_images=None, sigma=0):
    """Mean PSNR-Y on val (0751–0800). noise-aware uses σ=25."""
    from data import lr_kind

    g.eval()
    layout = Layout(data_root)
    scores = []
    ids = VAL_IDS if max_images is None else VAL_IDS[:max_images]
    kind = lr_kind(scale, sigma)
    for img_id in ids:
        lr = load_png(layout.full(kind, img_id))
        hr = crop_hr(load_png(layout.full("HR", img_id)), lr.shape[:2], scale)
        t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float().to(device)
        sr = g(t).clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
        sr = to_uint8(sr).astype(np.float32) / 255.0
        h, w = sr.shape[:2]
        hr = hr[:h, :w]
        scores.append(psnr(rgb_to_y(sr), rgb_to_y(hr)))
    g.train()
    return float(np.mean(scores))


@torch.no_grad()
def validate_psnr_lpips(g, data_root, scale, device, lpips_fn, max_images=None):
    """Mean PSNR-Y and LPIPS on clean val (no border shave; matches Stage A best_psnr)."""
    g.eval()
    layout = Layout(data_root)
    psnrs, lpips_scores = [], []
    ids = VAL_IDS if max_images is None else VAL_IDS[:max_images]
    for img_id in ids:
        lr = load_png(layout.full(f"LR{scale}", img_id))
        hr = crop_hr(load_png(layout.full("HR", img_id)), lr.shape[:2], scale)
        t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float().to(device)
        sr = g(t).clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
        sr = to_uint8(sr).astype(np.float32) / 255.0
        h, w = sr.shape[:2]
        hr = hr[:h, :w]
        psnrs.append(psnr(rgb_to_y(sr), rgb_to_y(hr)))
        lpips_scores.append(lpips_fn(sr, hr))
    g.train()
    return float(np.mean(psnrs)), float(np.mean(lpips_scores))

def save_ckpt(path, g, opt, scaler, step, best_psnr, best_step, args, **extra):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    blob = {
        "iter": step,
        "g": g.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_psnr": best_psnr,
        "best_step": best_step,
        "args": vars(args),
    }
    blob.update(extra)
    torch.save(blob, path)


def train_stage_a(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    g = Generator(scale=args.scale).to(device)
    opt = torch.optim.Adam(g.parameters(), lr=args.lr, betas=(0.9, 0.99))
    scaler = _amp_scaler(device)
    l1 = nn.L1Loss()

    start_step = 0
    best_psnr = -1.0
    best_step = 0
    resume = args.resume
    if resume is None and not args.overfit:
        resume = latest_ckpt(args.ckpt_dir, stage="A")
    if args.init and resume is None:
        init_blob = load_ckpt_blob(args.init, device)
        load_g_weights(g, init_blob, label="init G")
        print(f"init G from {args.init} (fresh opt, iters={args.iters}, lr={args.lr})")
        with torch.no_grad():
            dummy = torch.randn(1, 3, args.patch_lr, args.patch_lr, device=device)
            out = g(dummy)
            expect = (1, 3, args.patch_lr * args.scale, args.patch_lr * args.scale)
            assert out.shape == expect, f"shape {tuple(out.shape)} != {expect}"
            print(f"shape ok: LR {args.patch_lr} -> HR {tuple(out.shape)}")
    elif resume:
        ckpt = load_ckpt_blob(resume, device)
        g.load_state_dict(ckpt["g"])
        opt.load_state_dict(ckpt["opt"])
        if ckpt.get("scaler") and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["iter"])
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        best_step = int(ckpt.get("best_step", 0))
        print(f"resumed {resume} at iter {start_step} (best PSNR-Y {best_psnr:.3f} @ {best_step})")

    val_sigma = 25 if args.noise_aware else 0

    ds = SubImagePairs(
        args.data,
        scale=args.scale,
        patch_lr=args.patch_lr,
        noise_aware=args.noise_aware,
        augment=not args.overfit,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        worker_init_fn=worker_init if args.workers > 0 else None,
    )

    if args.noise_aware:
        milestones = []
    elif args.iters >= 60000:
        milestones = [30000, 45000]
    else:
        milestones = [args.iters // 2, (3 * args.iters) // 4]

    def lr_at(step):
        lr = args.lr
        for m in milestones:
            if step >= m:
                lr *= 0.5
        return lr

    g.train()
    data_iter = iter(loader)
    fixed_batch = None
    if args.overfit:
        fixed_batch = next(data_iter)
        print(f"overfit batch LR {tuple(fixed_batch[0].shape)} HR {tuple(fixed_batch[1].shape)}")

    t0 = time.perf_counter()
    running = 0.0
    log_every = 50 if args.overfit else 100
    ckpt_every = args.ckpt_every
    val_every = args.val_every

    for step in range(start_step, args.iters):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)

        if args.overfit:
            lr, hr = fixed_batch
        else:
            try:
                lr, hr = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                lr, hr = next(data_iter)

        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with _amp_ctx(device):
            sr = g(lr)
            loss = l1(sr, hr)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        running += float(loss.item())
        if (step + 1) % log_every == 0:
            dt = time.perf_counter() - t0
            it_s = log_every / max(dt, 1e-6)
            print(
                f"[{step+1}/{args.iters}] loss={running/log_every:.5f} "
                f"lr={lr_at(step):.2e}  {it_s:.2f} it/s"
            )
            running = 0.0
            t0 = time.perf_counter()

        if not args.overfit and (step + 1) % ckpt_every == 0:
            path = os.path.join(
                args.ckpt_dir, f"stageA_x{args.scale}_seed{args.seed}_iter{step+1:06d}.pt"
            )
            save_ckpt(path, g, opt, scaler, step + 1, best_psnr, best_step, args)
            print(f"saved {path}")

        if not args.overfit and (step + 1) % val_every == 0:
            val = validate_psnr(g, args.data, args.scale, device, sigma=val_sigma)
            tag = f"σ={val_sigma}" if val_sigma else "clean"
            print(f"val PSNR-Y ({tag}) @ {step+1}: {val:.3f} dB (best {best_psnr:.3f} @ {best_step})")
            if val > best_psnr:
                best_psnr, best_step = val, step + 1
                best_path = os.path.join(
                    args.ckpt_dir, f"stageA_x{args.scale}_seed{args.seed}_best.pt"
                )
                save_ckpt(best_path, g, opt, scaler, step + 1, best_psnr, best_step, args)
                print(f"new best -> {best_path}")

    if args.overfit:
        print(f"overfit done. final loss={float(loss.item()):.6f} (should be near 0)")
        return

    final = os.path.join(args.ckpt_dir, f"stageA_x{args.scale}_seed{args.seed}_iter{args.iters:06d}.pt")
    save_ckpt(final, g, opt, scaler, args.iters, best_psnr, best_step, args)
    best_path = os.path.join(args.ckpt_dir, f"stageA_x{args.scale}_seed{args.seed}_best.pt")
    if not os.path.isfile(best_path):
        save_ckpt(best_path, g, opt, scaler, args.iters, best_psnr, best_step, args)
        print(f"no val best yet; copied final -> {best_path}")
    print(f"finished Stage A. best val PSNR-Y {best_psnr:.3f} dB at iter {best_step}")
    print(f"final ckpt {final}")


def _select_stage_b(val_log, stage_a_psnr, ckpt_dir, scale, seed):
    """Lowest-LPIPS ckpt within PSNR_TOL of Stage A; else iter 10k."""
    if not val_log:
        return None, None, None, "no validation entries"

    eligible = [e for e in val_log if e["psnr"] >= stage_a_psnr - PSNR_TOL]
    if eligible:
        best = min(eligible, key=lambda e: e["lpips"])
        reason = (
            f"lowest val LPIPS among PSNR within {PSNR_TOL} dB of Stage A "
            f"({stage_a_psnr:.3f})"
        )
    else:
        tenk = [e for e in val_log if e["iter"] == 10000]
        best = tenk[0] if tenk else val_log[0]
        reason = (
            f"no ckpt within {PSNR_TOL} dB of Stage A ({stage_a_psnr:.3f}); "
            f"fallback iter {best['iter']}"
        )

    src = os.path.join(ckpt_dir, f"stageB_x{scale}_seed{seed}_iter{best['iter']:06d}.pt")
    dst = os.path.join(ckpt_dir, f"stageB_x{scale}_seed{seed}_best.pt")
    if os.path.isfile(src):
        blob = load_ckpt_blob(src, "cpu")
        blob["selection"] = {
            "stage_a_psnr": stage_a_psnr,
            "chosen_iter": best["iter"],
            "chosen_psnr": best["psnr"],
            "chosen_lpips": best["lpips"],
            "reason": reason,
            "val_log": val_log,
        }
        torch.save(blob, dst)
        print(f"Stage B selection -> {dst}")
        print(
            f"  iter {best['iter']}: PSNR-Y {best['psnr']:.3f} | LPIPS {best['lpips']:.4f} "
            f"({reason})"
        )
    else:
        print(f"WARNING: expected checkpoint missing: {src}")

    log_path = os.path.join(ckpt_dir, f"stageB_x{scale}_seed{seed}_val.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stage_a_psnr": stage_a_psnr,
                "psnr_tol": PSNR_TOL,
                "chosen_iter": best["iter"],
                "chosen_psnr": best["psnr"],
                "chosen_lpips": best["lpips"],
                "reason": reason,
                "val_log": val_log,
            },
            f,
            indent=2,
        )
    print(f"wrote {log_path}")
    return best["iter"], best["psnr"], best["lpips"], reason


def train_stage_b(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    if args.init is None:
        raise SystemExit(
            "Stage B requires --init pointing at a Stage A generator checkpoint "
            "(e.g. .../gan_l1_x8/stageA_x8_seed0_best.pt)."
        )

    g = Generator(scale=args.scale).to(device)
    d = Discriminator().to(device)
    opt_g = torch.optim.Adam(g.parameters(), lr=args.lr, betas=(0.9, 0.99))
    opt_d = torch.optim.Adam(d.parameters(), lr=args.lr, betas=(0.9, 0.99))
    scaler = _amp_scaler(device)
    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    vgg = VGGLoss(device=device)

    init_blob = load_ckpt_blob(args.init, device)
    load_g_weights(g, init_blob, label="init G")
    stage_a_psnr = float(init_blob.get("best_psnr", -1.0))
    print(f"init G from {args.init} (Stage A best PSNR-Y={stage_a_psnr:.3f})")

    if args.d_init:
        d_blob = load_ckpt_blob(args.d_init, device)
        if "d" not in d_blob:
            raise SystemExit(f"--d_init has no 'd' key: {args.d_init}")
        d.load_state_dict(d_blob["d"])
        print(f"init D from {args.d_init}")

    start_step = 0
    val_log = []
    resume = args.resume
    if resume is None and not args.overfit:
        resume = latest_ckpt(args.ckpt_dir, stage="B")
    if resume:
        ckpt = load_ckpt_blob(resume, device)
        g.load_state_dict(ckpt["g"])
        if "d" in ckpt:
            d.load_state_dict(ckpt["d"])
        if "opt_g" in ckpt:
            opt_g.load_state_dict(ckpt["opt_g"])
        elif "opt" in ckpt:
            opt_g.load_state_dict(ckpt["opt"])
        if "opt_d" in ckpt:
            opt_d.load_state_dict(ckpt["opt_d"])
        if ckpt.get("scaler") and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["iter"])
        stage_a_psnr = float(ckpt.get("stage_a_psnr", stage_a_psnr))
        val_log = list(ckpt.get("val_log", []))
        print(f"resumed {resume} at iter {start_step}")

    if stage_a_psnr < 0:
        print("Stage A PSNR missing in init; measuring once on val from --init weights…")
        cur = {k: v.detach().clone() for k, v in g.state_dict().items()}
        load_g_weights(g, init_blob, label="re-init G")
        stage_a_psnr = validate_psnr(g, args.data, args.scale, device)
        g.load_state_dict(cur)
        print(f"Stage A reference PSNR-Y = {stage_a_psnr:.3f} dB")

    ds = SubImagePairs(
        args.data,
        scale=args.scale,
        patch_lr=args.patch_lr,
        noise_aware=args.noise_aware,
        augment=not args.overfit,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        worker_init_fn=worker_init if args.workers > 0 else None,
    )

    lpips_fn = None if args.overfit else LPIPS(device=device)
    g.train()
    d.train()
    data_iter = iter(loader)
    fixed_batch = None
    if args.overfit:
        fixed_batch = next(data_iter)
        print(f"overfit batch LR {tuple(fixed_batch[0].shape)} HR {tuple(fixed_batch[1].shape)}")

    t0 = time.perf_counter()
    run_g = run_d = 0.0
    log_every = 50 if args.overfit else 100

    for step in range(start_step, args.iters):
        if args.overfit:
            lr, hr = fixed_batch
        else:
            try:
                lr, hr = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                lr, hr = next(data_iter)

        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        ones = torch.ones(lr.size(0), 1, device=device)
        zeros = torch.zeros(lr.size(0), 1, device=device)

        opt_d.zero_grad(set_to_none=True)
        with _amp_ctx(device):
            with torch.no_grad():
                sr_det = g(lr).clamp(0, 1)
            loss_d = bce(d(hr), ones) + bce(d(sr_det.detach()), zeros)
        scaler.scale(loss_d).backward()
        scaler.step(opt_d)
        scaler.update()

        opt_g.zero_grad(set_to_none=True)
        with _amp_ctx(device):
            sr = g(lr)
            loss_pix = l1(sr, hr)
            loss_adv = bce(d(sr), ones)
        loss_vgg = vgg(sr.float(), hr.float())  # float32 under AMP
        loss_g = W_VGG * loss_vgg + W_L1 * loss_pix.float() + W_ADV * loss_adv.float()
        scaler.scale(loss_g).backward()
        scaler.step(opt_g)
        scaler.update()

        run_g += float(loss_g.item())
        run_d += float(loss_d.item())
        if (step + 1) % log_every == 0:
            dt = time.perf_counter() - t0
            it_s = log_every / max(dt, 1e-6)
            print(
                f"[{step+1}/{args.iters}] "
                f"G={run_g/log_every:.4f} (vgg={float(loss_vgg):.4f} "
                f"l1={float(loss_pix):.4f} adv={float(loss_adv):.4f}) "
                f"D={run_d/log_every:.4f}  {it_s:.2f} it/s"
            )
            run_g = run_d = 0.0
            t0 = time.perf_counter()

        if not args.overfit and (step + 1) % args.ckpt_every == 0:
            path = os.path.join(
                args.ckpt_dir, f"stageB_x{args.scale}_seed{args.seed}_iter{step+1:06d}.pt"
            )
            save_ckpt(
                path,
                g,
                opt_g,
                scaler,
                step + 1,
                best_psnr=-1.0,
                best_step=0,
                args=args,
                d=d.state_dict(),
                opt_g=opt_g.state_dict(),
                opt_d=opt_d.state_dict(),
                stage_a_psnr=stage_a_psnr,
                val_log=val_log,
            )
            print(f"saved {path}")

        if not args.overfit and (step + 1) % args.val_every == 0:
            val_p, val_l = validate_psnr_lpips(g, args.data, args.scale, device, lpips_fn)
            entry = {"iter": step + 1, "psnr": val_p, "lpips": val_l}
            val_log.append(entry)
            print(
                f"val @ {step+1}: PSNR-Y {val_p:.3f} dB | LPIPS {val_l:.4f} "
                f"(Stage A {stage_a_psnr:.3f}; keep if ≥ {stage_a_psnr - PSNR_TOL:.3f})"
            )

    if args.overfit:
        print(f"overfit done. final G loss={float(loss_g.item()):.6f}")
        return

    final = os.path.join(
        args.ckpt_dir, f"stageB_x{args.scale}_seed{args.seed}_iter{args.iters:06d}.pt"
    )
    save_ckpt(
        final,
        g,
        opt_g,
        scaler,
        args.iters,
        best_psnr=-1.0,
        best_step=0,
        args=args,
        d=d.state_dict(),
        opt_g=opt_g.state_dict(),
        opt_d=opt_d.state_dict(),
        stage_a_psnr=stage_a_psnr,
        val_log=val_log,
    )
    print(f"finished Stage B. final ckpt {final}")
    _select_stage_b(val_log, stage_a_psnr, args.ckpt_dir, args.scale, args.seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--scale", type=int, choices=[8, 16], default=8)
    ap.add_argument("--data", default=os.environ.get("AVAI_DATA", "data/prepared"))
    ap.add_argument("--ckpt_dir", default=None, help="default: ckpt/gan_l1_x{scale} or gan_x{scale}")
    ap.add_argument("--resume", default=None, help="checkpoint path; default = latest in ckpt_dir")
    ap.add_argument(
        "--init",
        default=None,
        help="Init generator weights (Stage B from Stage A; ×16 Stage A from ×8; gan_na)",
    )
    ap.add_argument(
        "--d_init",
        default=None,
        help="Init discriminator from a Stage B checkpoint (×16 Stage B from ×8 D)",
    )
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patch_lr", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--val_every", type=int, default=None)
    ap.add_argument("--overfit", action="store_true", help="300-iter single-batch sanity check")
    ap.add_argument("--noise_aware", action="store_true")
    args = ap.parse_args()

    if args.ckpt_dir is None:
        tag = "gan_l1" if args.stage == "A" else "gan"
        if args.noise_aware:
            tag += "_na"
        args.ckpt_dir = os.path.join("ckpt", f"{tag}_x{args.scale}")

    if args.lr is None:
        if args.noise_aware and args.stage == "A":
            args.lr = 5e-5  # noise-aware default
        else:
            args.lr = 2e-4 if args.stage == "A" else 1e-4
    if args.iters is None:
        if args.overfit:
            args.iters = 300
        elif args.noise_aware and args.stage == "A":
            args.iters = 10000
        elif args.stage == "A":
            args.iters = 20000 if args.scale == 16 else 60000
        else:
            args.iters = 10000 if args.scale == 16 else 30000
    if args.val_every is None:
        if args.noise_aware and args.stage == "A":
            args.val_every = 2000
        elif args.stage == "A":
            args.val_every = 5000
        else:
            args.val_every = 10000  # Stage B: 10k/20k/30k
    if args.patch_lr is None:
        args.patch_lr = 24 if args.scale == 8 else 12

    if args.stage == "A":
        train_stage_a(args)
    else:
        train_stage_b(args)


if __name__ == "__main__":
    main()
