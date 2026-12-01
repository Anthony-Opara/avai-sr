"""Evaluate one method in one setting and write per-image metrics to <results>/<protocol>.csv.

Protocols:
  FULL  all 100 test images at full resolution (feed-forward methods)
  S20   20 test images, scored on a fixed 512x512 HR crop (all methods)
  S10   first 10 S20 images (DIP under noise)

Examples:
  python eval.py --method bicubic --protocol FULL --scale 8 --sigma 0
  python eval.py --method bicubic --protocol S20 --scale 16 --sigma 0
  python eval.py --method dip --protocol S20 --scale 8 --sigma 0 --n_iter 3000
  python eval.py --method swinir --protocol FULL --scale 8 --sigma 0 --ckpt /path/to/SwinIR-M_x8.pth
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from data import S10_IDS, S20_IDS, TEST_IDS, Layout, crop_slices, factor, lr_kind
from degrade import crop_hr, load_png, save_png, to_uint8
from metrics import LPIPS, evaluate

KEY = ["method", "setting", "protocol", "scale", "sigma", "img_id"]
PROTOCOL_IDS = {"FULL": TEST_IDS, "S20": S20_IDS, "S10": S10_IDS}


def build_method(name, scale, args):
    if name == "bicubic":
        from methods.bicubic import Bicubic

        return Bicubic(scale)
    if name == "dip":
        from methods.dip import DIP

        return DIP(
            scale,
            n_iter=args.n_iter,
            channels=args.dip_channels,
            seed=args.seed,
            curve_dir=args.curve_dir,
        )
    if name in ("gan_l1", "gan"):
        from methods.gan_wrap import GANSR

        return GANSR(scale, ckpt=args.ckpt, name=name)
    if name == "swinir":
        from methods.swinir_wrap import SwinIRSR

        return SwinIRSR(
            scale,
            ckpt=args.ckpt,
            tile=args.tile,
            cascade_x2=args.setting == "cascade",
        )
    raise ValueError(f"unknown method: {name}")


def write_results(rows, path):
    """Append rows; replace any existing rows with the same key."""
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path, dtype={"img_id": str, "setting": str})
        new_keys = set(map(tuple, new[KEY].astype(str).values))
        keep = ~old[KEY].astype(str).apply(tuple, axis=1).isin(new_keys)
        new = pd.concat([old[keep], new], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new.to_csv(path, index=False)


def run_one(method, layout, protocol, scale, sigma, img_id, coords):
    """Return (sr, hr, seconds) for one image, cropped to the protocol region."""
    kind = lr_kind(scale, sigma)
    if protocol == "FULL" or method.input_kind == "full":
        lr = load_png(layout.full(kind, img_id))
        t0 = time.perf_counter()
        sr = method(lr)
        secs = time.perf_counter() - t0
        hr = crop_hr(load_png(layout.full("HR", img_id)), lr.shape[:2], scale)
        if protocol != "FULL":
            ys, xs = crop_slices(*coords[img_id], factor("HR"))
            sr, hr = sr[ys, xs], hr[ys, xs]
    else:
        lr = load_png(layout.crop(kind, img_id))
        t0 = time.perf_counter()
        sr = method(lr)
        secs = time.perf_counter() - t0
        hr = load_png(layout.crop("HR", img_id))
    return sr, hr, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True)
    ap.add_argument("--protocol", choices=list(PROTOCOL_IDS), required=True)
    ap.add_argument("--scale", type=int, choices=[8, 16], required=True)
    ap.add_argument("--sigma", type=int, choices=[0, 5, 10, 25, 50], default=0)
    ap.add_argument("--setting", default="default", help="free-text tag, e.g. mismatched, noise_aware, cascade")
    ap.add_argument("--data", default=os.environ.get("AVAI_DATA", "data/prepared"))
    ap.add_argument("--results", default="results")
    ap.add_argument("--outputs", default="outputs", help="where SR images are saved")
    ap.add_argument("--save_full", type=int, default=0, help="save SR images for the first N FULL images")
    ap.add_argument("--ids", default=None, help="comma-separated image ids (overrides the protocol list)")
    ap.add_argument("--n_iter", type=int, default=3000, help="DIP iterations (N*); ignored by other methods")
    ap.add_argument("--dip_channels", type=int, default=128, help="DIP skip width (64 if OOM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curve_dir", default=None, help="if set, DIP saves per-image loss curves here")
    ap.add_argument("--ckpt", default=None, help="generator checkpoint for gan_l1 / gan / swinir")
    ap.add_argument("--tile", type=int, default=None, help="SwinIR LR tile size (e.g. 128) if OOM")
    args = ap.parse_args()

    if args.scale == 16 and args.sigma not in (0, 25):
        ap.error("x16 is prepared only for sigma 0 and 25")
    if args.method == "dip" and args.protocol == "FULL":
        ap.error("DIP is per-image optimisation; use protocol S20 or S10 (crops), not FULL")
    if args.method in ("gan_l1", "gan") and not args.ckpt:
        ap.error(f"--ckpt is required for method {args.method}")

    layout = Layout(args.data)
    method = build_method(args.method, args.scale, args)
    lpips_fn = LPIPS()
    coords = None
    if args.protocol != "FULL":
        with open(layout.coords()) as f:
            coords = json.load(f)
    ids = args.ids.split(",") if args.ids else PROTOCOL_IDS[args.protocol]
    img_dir = os.path.join(
        args.outputs, args.protocol, f"{args.method}_{args.setting}", f"x{args.scale}_sigma{args.sigma}"
    )

    rows = []
    for n, img_id in enumerate(tqdm(ids, desc=f"{args.method} {args.protocol} x{args.scale} sigma{args.sigma}")):
        if hasattr(method, "_img_id"):
            method._img_id = img_id
        sr, hr, secs = run_one(method, layout, args.protocol, args.scale, args.sigma, img_id, coords)
        sr = to_uint8(sr).astype(np.float32) / 255.0
        m = evaluate(sr, hr, args.scale, lpips_fn)
        rows.append({
            "method": args.method, "setting": args.setting, "protocol": args.protocol,
            "scale": args.scale, "sigma": args.sigma, "img_id": img_id, **m, "seconds": round(secs, 4),
        })
        if args.protocol != "FULL" or n < args.save_full:
            os.makedirs(img_dir, exist_ok=True)
            save_png(sr, os.path.join(img_dir, f"{img_id}.png"))

    write_results(rows, os.path.join(args.results, f"{args.protocol}.csv"))
    df = pd.DataFrame(rows)
    print(
        f"{args.method} [{args.setting}] {args.protocol} x{args.scale} sigma={args.sigma} (n={len(df)}): "
        f"PSNR-Y {df.psnr_y.mean():.2f} ± {df.psnr_y.std():.2f} | "
        f"SSIM-Y {df.ssim_y.mean():.4f} ± {df.ssim_y.std():.4f} | "
        f"LPIPS {df.lpips.mean():.4f} ± {df.lpips.std():.4f} | "
        f"PSNR-RGB {df.psnr_rgb.mean():.2f}"
    )


if __name__ == "__main__":
    main()
