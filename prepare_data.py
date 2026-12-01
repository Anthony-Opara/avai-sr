"""Build every dataset variant once from raw DIV2K, verify HR/LR alignment, and optionally zip the result.

Expects the four extracted DIV2K archives under --raw:
  DIV2K_train_HR/0001.png, DIV2K_valid_HR/0801.png, DIV2K_train_LR_x8/0001x8.png, DIV2K_valid_LR_x8/0801x8.png

Writes under --out:
  full/<kind>/<id>.png   val + test images: HR, LR8, LR16, LR8_sigma{5,10,25,50}; LR16_sigma25 for test only
  crops/<kind>/<id>.png  centred evaluation crops for S20 + DIP tuning ids; crops/coords.json
  sub/<kind>/<id>_<y>_<x>.png  aligned training sub-images (HR 480, LR8 60, LR16 30) for train ids
  alignment.csv          per-image alignment check
"""
import argparse
import csv
import json
import os
import shutil
import sys
import zipfile

import numpy as np
from tqdm import tqdm

from data import (
    CROP_IDS, SUB_HR, TEST_IDS, TRAIN_IDS, VAL_IDS,
    Layout, crop_origin, crop_slices, factor, lr_kind,
)
from degrade import SIGMAS, add_noise, crop_hr, make_x16, noise_seed, pil_resize, read_u8, to_uint8
from metrics import psnr

# Minimum agreement with a direct PIL downscale. Two-step x16 (HR->LR8->LR16) differs from one-step HR->LR16
# by more on highly textured images, so its bar is lower; a 1-pixel HR shift still falls below both.
ALIGN_MIN_DB = {"psnr_x8": 45.0, "psnr_x16": 40.0}
SPLITS = {"train": TRAIN_IDS, "val": VAL_IDS, "test": TEST_IDS}


def raw_paths(raw, img_id):
    split = "train" if int(img_id) <= 800 else "valid"
    return (
        os.path.join(raw, f"DIV2K_{split}_HR", f"{img_id}.png"),
        os.path.join(raw, f"DIV2K_{split}_LR_x8", f"{img_id}x8.png"),
    )


def save(arr, path):
    from PIL import Image

    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


def alignment(img_id, hr, lr8, lr16):
    """PSNR of PIL-bicubic HR downscale vs official LR8 / our LR16."""
    h8, w8 = lr8.shape[:2]
    h16, w16 = lr16.shape[:2]
    down8 = pil_resize(np.ascontiguousarray(crop_hr(hr, (h8, w8), 8)), (w8, h8))
    down16 = pil_resize(np.ascontiguousarray(crop_hr(hr, (h16, w16), 16)), (w16, h16))
    return {
        "img_id": img_id,
        "psnr_x8": round(psnr(down8 / 255.0, lr8 / 255.0), 3),
        "psnr_x16": round(psnr(down16 / 255.0, lr16 / 255.0), 3),
    }


def write_sub_images(layout, img_id, hr, lr8, lr16):
    """Non-overlapping 480² HR tiles with matching LR8/LR16."""
    h16, w16 = lr16.shape[:2]
    n = 0
    for y in range(0, 16 * h16 - SUB_HR + 1, SUB_HR):
        for x in range(0, 16 * w16 - SUB_HR + 1, SUB_HR):
            name = f"{img_id}_{y:04d}_{x:04d}.png"
            save(hr[y:y + SUB_HR, x:x + SUB_HR], layout.sub("HR", name))
            save(lr8[y // 8:(y + SUB_HR) // 8, x // 8:(x + SUB_HR) // 8], layout.sub("LR8", name))
            save(lr16[y // 16:(y + SUB_HR) // 16, x // 16:(x + SUB_HR) // 16], layout.sub("LR16", name))
            n += 1
    return n


def eval_variants(img_id, lr8, lr16, is_test):
    variants = {"LR8": lr8, "LR16": lr16}
    for s in SIGMAS:
        variants[lr_kind(8, s)] = to_uint8(add_noise(lr8 / 255.0, s, noise_seed(img_id, s)))
    if is_test:
        variants[lr_kind(16, 25)] = to_uint8(add_noise(lr16 / 255.0, 25, noise_seed(img_id, 25, on_lr16=True)))
    return variants


def zip_folder(folder, zip_path):
    parent = os.path.dirname(os.path.abspath(folder))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for dirpath, _, files in os.walk(folder):
            for f in sorted(files):
                path = os.path.join(dirpath, f)
                zf.write(path, os.path.relpath(path, parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder containing the extracted DIV2K archives")
    ap.add_argument("--out", required=True, help="output folder, e.g. /content/prepared")
    ap.add_argument("--splits", default="train,val,test", help="comma-separated subset of train,val,test")
    ap.add_argument("--zip", default=None, help="optional path of a zip of --out")
    args = ap.parse_args()

    layout = Layout(args.out)
    splits = [s.strip() for s in args.splits.split(",")]
    ids = [i for s in splits for i in SPLITS[s]]
    align_rows, coords, n_sub = [], {}, 0

    for img_id in tqdm(ids, desc="images"):
        hr_path, lr_path = raw_paths(args.raw, img_id)
        hr, lr8 = read_u8(hr_path), read_u8(lr_path)
        lr16 = make_x16(lr8)
        align_rows.append(alignment(img_id, hr, lr8, lr16))

        if img_id in TRAIN_IDS:
            n_sub += write_sub_images(layout, img_id, hr, lr8, lr16)
            continue

        os.makedirs(os.path.dirname(layout.full("HR", img_id)), exist_ok=True)
        shutil.copyfile(hr_path, layout.full("HR", img_id))
        variants = eval_variants(img_id, lr8, lr16, img_id in TEST_IDS)
        for kind, img in variants.items():
            save(img, layout.full(kind, img_id))

        if img_id in CROP_IDS:
            a, b = crop_origin(*lr8.shape[:2])
            coords[img_id] = [a, b]
            for kind, img in {"HR": hr, **variants}.items():
                ys, xs = crop_slices(a, b, factor(kind))
                save(np.ascontiguousarray(img[ys, xs]), layout.crop(kind, img_id))

    if coords:
        os.makedirs(os.path.dirname(layout.coords()), exist_ok=True)
        with open(layout.coords(), "w") as f:
            json.dump(coords, f, indent=1)

    with open(os.path.join(args.out, "alignment.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["img_id", "psnr_x8", "psnr_x16"])
        w.writeheader()
        w.writerows(align_rows)

    x8 = np.array([r["psnr_x8"] for r in align_rows])
    x16 = np.array([r["psnr_x16"] for r in align_rows])
    print(f"images: {len(ids)} | training sub-images: {n_sub} | crops: {len(coords)}")
    print(f"alignment x8  (PIL-bicubic HR/8  vs official LR8): mean {x8.mean():.2f} dB, min {x8.min():.2f} dB")
    print(f"alignment x16 (PIL-bicubic HR/16 vs our LR16):     mean {x16.mean():.2f} dB, min {x16.min():.2f} dB")

    bad = [r for r in align_rows if any(r[k] < v for k, v in ALIGN_MIN_DB.items())]
    if bad:
        print(f"ALIGNMENT FAILED for {len(bad)} images (thresholds {ALIGN_MIN_DB}): {[r['img_id'] for r in bad][:20]}")
        sys.exit(1)

    if args.zip:
        print(f"zipping {args.out} -> {args.zip}")
        zip_folder(args.out, args.zip)
    print("done")


if __name__ == "__main__":
    main()
