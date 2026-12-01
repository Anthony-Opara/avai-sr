"""Fine-tune SwinIR for noise robustness or x16.

Noise-aware:
  python finetune_swinir.py --noise_aware --scale 8 --data /content/prepared \\
      --init /content/drive/MyDrive/avai/ckpt/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth \\
      --ckpt_dir /content/drive/MyDrive/avai/ckpt/swinir_na_x8

x16:
  python finetune_swinir.py --scale 16 --patch_lr 24 --iters 8000 ...
"""
import argparse
import glob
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

from data import VAL_IDS, Layout, SubImagePairs, lr_kind
from degrade import crop_hr, load_png, to_uint8
from metrics import psnr, rgb_to_y
from methods.swinir_wrap import build_swinir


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


def latest_ckpt(ckpt_dir):
    paths = sorted(glob.glob(os.path.join(ckpt_dir, "swinir_*_iter*.pt")))
    return paths[-1] if paths else None


def load_blob(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def validate_psnr(net, data_root, scale, device, sigma=0, max_images=None):
    net.eval()
    layout = Layout(data_root)
    scores = []
    ids = VAL_IDS if max_images is None else VAL_IDS[:max_images]
    kind = lr_kind(scale, sigma)
    for img_id in ids:
        lr = load_png(layout.full(kind, img_id))
        hr = crop_hr(load_png(layout.full("HR", img_id)), lr.shape[:2], scale)
        t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float().to(device)
        _, _, h_old, w_old = t.size()
        ws = 8
        h_pad = (h_old // ws + 1) * ws - h_old
        w_pad = (w_old // ws + 1) * ws - w_old
        t_pad = torch.cat([t, torch.flip(t, [2])], 2)[:, :, : h_old + h_pad, :]
        t_pad = torch.cat([t_pad, torch.flip(t_pad, [3])], 3)[:, :, :, : w_old + w_pad]
        sr = net(t_pad)[..., : h_old * scale, : w_old * scale]
        sr = sr.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
        sr = to_uint8(sr).astype(np.float32) / 255.0
        h, w = sr.shape[:2]
        hr = hr[:h, :w]
        scores.append(psnr(rgb_to_y(sr), rgb_to_y(hr)))
    net.train()
    return float(np.mean(scores))


def save_ckpt(path, net, opt, scaler, step, best_psnr, best_step, args):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "iter": step,
            "params": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_psnr": best_psnr,
            "best_step": best_step,
            "args": vars(args),
        },
        path,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, choices=[8, 16], default=8)
    ap.add_argument("--data", default=os.environ.get("AVAI_DATA", "data/prepared"))
    ap.add_argument("--init", required=True, help="pretrained / previous SwinIR .pth")
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--patch_lr", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--noise_aware", action="store_true")
    ap.add_argument(
        "--amp",
        action="store_true",
        help="use FP16 AMP (off by default: AMP can skip every Adam step on SwinIR)",
    )
    args = ap.parse_args()

    if args.ckpt_dir is None:
        tag = "swinir_na" if args.noise_aware else ("swinir_x16" if args.scale == 16 else "swinir_ft")
        args.ckpt_dir = os.path.join("ckpt", f"{tag}_x{args.scale}")
    if args.iters is None:
        args.iters = 5000 if args.noise_aware else (8000 if args.scale == 16 else 5000)
    if args.patch_lr is None:
        if args.noise_aware:
            args.patch_lr = 32
        elif args.scale == 16:
            args.patch_lr = 24
        else:
            args.patch_lr = 48

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    strict = args.scale == 8
    net = build_swinir(scale=args.scale).to(device)
    blob = load_blob(args.init, device)
    state = blob["params"] if isinstance(blob, dict) and "params" in blob else blob
    missing, unexpected = net.load_state_dict(state, strict=strict)
    if not strict:
        print(f"strict=False load: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  missing (first 8):", list(missing)[:8])
        with torch.no_grad():
            dummy = torch.randn(1, 3, args.patch_lr, args.patch_lr, device=device)
            out = net(dummy)
            expect = (1, 3, args.patch_lr * args.scale, args.patch_lr * args.scale)
            assert out.shape == expect, f"shape {tuple(out.shape)} != {expect}"
            print(f"shape ok: LR {args.patch_lr} -> HR {tuple(out.shape)}")

    for p in net.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"trainable params: {n_train/1e6:.2f}M  amp={args.amp}")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.99))
    # AMP off by default: on some Colab builds GradScaler can skip every SwinIR step.
    scaler = _amp_scaler(device) if args.amp else None
    l1 = nn.L1Loss()

    start_step = 0
    best_psnr = -1.0
    best_step = 0
    resume = args.resume or latest_ckpt(args.ckpt_dir)
    if resume and os.path.isfile(resume):
        ckpt = load_blob(resume, device)
        net.load_state_dict(ckpt["params"])
        if ckpt.get("opt"):
            opt.load_state_dict(ckpt["opt"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["iter"])
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        best_step = int(ckpt.get("best_step", 0))
        print(f"resumed {resume} at iter {start_step}")

    ds = SubImagePairs(
        args.data,
        scale=args.scale,
        patch_lr=args.patch_lr,
        noise_aware=args.noise_aware,
        augment=True,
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

    val_sigma = 25 if args.noise_aware else 0
    net.train()
    data_iter = iter(loader)
    t0 = time.perf_counter()
    running = 0.0
    probe = next(net.parameters()).detach().clone()

    for step in range(start_step, args.iters):
        try:
            lr, hr = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            lr, hr = next(data_iter)
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        if args.amp:
            with _amp_ctx(device):
                sr = net(lr)
                if sr.shape[-2:] != hr.shape[-2:]:
                    sr = sr[..., : hr.shape[-2], : hr.shape[-1]]
                loss = l1(sr, hr)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            sr = net(lr)
            if sr.shape[-2:] != hr.shape[-2:]:
                sr = sr[..., : hr.shape[-2], : hr.shape[-1]]
            loss = l1(sr, hr)
            loss.backward()
            opt.step()

        running += float(loss.item())
        if step + 1 == start_step + 20:
            delta = (next(net.parameters()).detach() - probe).abs().max().item()
            print(f"weight Δ after 20 steps: {delta:.6e}")
            if delta < 1e-12:
                raise RuntimeError(
                    "SwinIR weights did not change after 20 steps — training is a no-op."
                )
        if (step + 1) % 100 == 0:
            dt = time.perf_counter() - t0
            print(f"[{step+1}/{args.iters}] loss={running/100:.5f}  {100/max(dt,1e-6):.2f} it/s")
            running = 0.0
            t0 = time.perf_counter()

        if (step + 1) % args.ckpt_every == 0:
            path = os.path.join(args.ckpt_dir, f"swinir_x{args.scale}_seed{args.seed}_iter{step+1:06d}.pt")
            save_ckpt(path, net, opt, scaler, step + 1, best_psnr, best_step, args)
            print(f"saved {path}")

        if (step + 1) % args.val_every == 0:
            val = validate_psnr(net, args.data, args.scale, device, sigma=val_sigma)
            tag = f"σ={val_sigma}" if val_sigma else "clean"
            print(f"val PSNR-Y ({tag}) @ {step+1}: {val:.3f} dB (best {best_psnr:.3f} @ {best_step})")
            if val > best_psnr:
                best_psnr, best_step = val, step + 1
                best = os.path.join(args.ckpt_dir, f"swinir_x{args.scale}_seed{args.seed}_best.pt")
                save_ckpt(best, net, opt, scaler, step + 1, best_psnr, best_step, args)
                print(f"new best -> {best}")

    final = os.path.join(args.ckpt_dir, f"swinir_x{args.scale}_seed{args.seed}_iter{args.iters:06d}.pt")
    save_ckpt(final, net, opt, scaler, args.iters, best_psnr, best_step, args)
    best = os.path.join(args.ckpt_dir, f"swinir_x{args.scale}_seed{args.seed}_best.pt")
    if not os.path.isfile(best):
        save_ckpt(best, net, opt, scaler, args.iters, best_psnr, best_step, args)
        print(f"no val best yet; copied final -> {best}")
    print(f"finished. best val PSNR-Y {best_psnr:.3f} dB at iter {best_step}")


if __name__ == "__main__":
    main()
