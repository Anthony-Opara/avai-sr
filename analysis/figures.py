"""Build report figures from results CSVs.

  python analysis/figures.py --results results --out figures --which noise_curves
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load(results_dir, protocol):
    path = os.path.join(results_dir, f"{protocol}.csv")
    return pd.read_csv(path, dtype={"img_id": str, "setting": str})


def noise_curves(results_dir, out_dir, protocol="S20"):
    """PSNR / SSIM / LPIPS vs σ. Solid = mismatched, dashed = noise-aware."""
    df = _load(results_dir, protocol)
    if protocol == "S20":
        s10_path = os.path.join(results_dir, "S10.csv")
        if os.path.isfile(s10_path):
            s10 = pd.read_csv(s10_path, dtype={"img_id": str, "setting": str})
            dip = s10[(s10.method == "dip") & (s10.scale == 8)]
            df = pd.concat([df, dip], ignore_index=True)
    df = df[(df.scale == 8) & (df.sigma.isin([0, 5, 10, 25, 50]))].copy()

    methods = ["bicubic", "dip", "gan_l1", "gan", "swinir"]
    mismatched_settings = {
        "default", "mismatched", "stageA_best", "stageB_best", "pretrained_x8", "n4500_ch64",
    }
    # Prefer startswith("na_n") over "na" substring — that would also match "naive_".
    na_settings = {"noise_aware", "gan_na", "swinir_na"}

    def _is_na(setting):
        return setting in na_settings or str(setting).startswith("na_n")

    def _is_mismatched(setting):
        if _is_na(setting):
            return False
        return setting in mismatched_settings or str(setting).startswith("naive_")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharex=True)
    metrics = [("psnr_y", "PSNR-Y (dB)"), ("ssim_y", "SSIM-Y"), ("lpips", "LPIPS ↓")]
    colours = {
        "bicubic": "#7f7f7f",
        "dip": "#1f77b4",
        "gan_l1": "#2ca02c",
        "gan": "#ff7f0e",
        "swinir": "#d62728",
    }

    for ax, (col, ylabel) in zip(axes, metrics):
        for method in methods:
            sub = df[df.method == method]
            if sub.empty:
                continue
            m = sub[sub.setting.map(_is_mismatched)]
            if not m.empty:
                g = m.groupby("sigma")[col].mean().reindex([0, 5, 10, 25, 50])
                ax.plot(g.index, g.values, "-o", color=colours.get(method), label=method, markersize=4)
            n = sub[sub.setting.map(_is_na)]
            if not n.empty:
                g = n.groupby("sigma")[col].mean().reindex([0, 5, 10, 25, 50])
                ax.plot(
                    g.index, g.values, "--s", color=colours.get(method),
                    label=f"{method}_na", markersize=4,
                )
        ax.set_xlabel(r"$\sigma$")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 5, 10, 25, 50])
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    seen = set()
    uniq = [(h, l) for h, l in zip(handles, labels) if not (l in seen or seen.add(l))]
    fig.legend(
        *zip(*uniq), loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=min(6, len(uniq)), frameon=False, fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "noise_curves.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote {path}")


def dip_noise_curves(curve_dir, out_dir):
    """DIP PSNR vs iteration for each σ (*.npz / *.csv under curve_dir)."""
    files = sorted(glob.glob(os.path.join(curve_dir, "**", "*.npz"), recursive=True))
    files += sorted(glob.glob(os.path.join(curve_dir, "**", "*.csv"), recursive=True))
    if not files:
        print(f"no curve files under {curve_dir}; skip dip_noise_curves")
        return

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for path in files:
        name = os.path.basename(path)
        try:
            if path.endswith(".csv"):
                arr = pd.read_csv(path)
                it = arr.iloc[:, 0].values
                psnr = arr.iloc[:, 1].values if arr.shape[1] > 1 else arr.iloc[:, 0].values
            else:
                data = np.load(path)
                if isinstance(data, np.lib.npyio.NpzFile):
                    it = data["iter"] if "iter" in data else data[data.files[0]]
                    psnr = data["psnr_y"] if "psnr_y" in data else data[data.files[-1]]
                else:
                    it, psnr = data[:, 0], data[:, 1]
            ax.plot(it, psnr, label=name.replace(".npz", "").replace(".csv", ""), alpha=0.8)
        except (OSError, KeyError, ValueError, IndexError) as e:
            print(f"skip {path}: {e}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("PSNR-Y (dB)")
    ax.set_title("DIP under noise: PSNR vs iteration")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "dip_noise_curves.pdf")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def _read_rgb(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _find_sr(outputs_root, protocol, method, settings, scale, sigma, img_id):
    """Try common setting folder names under outputs/<protocol>/<method>_<setting>/."""
    for setting in settings:
        path = os.path.join(
            outputs_root, protocol, f"{method}_{setting}", f"x{scale}_sigma{sigma}", f"{img_id}.png"
        )
        if os.path.isfile(path):
            return path
    return None


def qual_noise(
    data_root,
    outputs_root,
    out_dir,
    img_id="0801",
    protocol="S20",
    scale=8,
):
    """Wide 2-row collage: σ=5 (top) and σ=50 (bottom). Fits a paper page width.

    Columns: HR, LR, bicubic, DIP (N*_σ), gan_l1, gan_na, SwinIR, swinir_na.
    """
    from data import lr_kind

    sigmas = [5, 50]
    # Order matters: first existing setting wins.
    panels = [
        ("HR", None, None),
        ("LR", None, None),
        ("bicubic", "bicubic", ["default", "mismatched"]),
        ("DIP", "dip", [f"na_n{n}" for n in (3500, 1500, 500)] + ["na_n3500", "na_n500", "n4500_ch64"]),
        ("gan_l1", "gan_l1", ["stageA_best", "default", "mismatched"]),
        ("gan_na", "gan_l1", ["gan_na", "noise_aware"]),
        ("SwinIR", "swinir", ["pretrained_x8", "default", "mismatched"]),
        ("swinir_na", "swinir", ["swinir_na", "noise_aware"]),
    ]
    # DIP N*_σ differs by σ; resolve per-row below.
    dip_by_sigma = {
        5: ["na_n3500", "na_n3500_ch64"],
        50: ["na_n500", "na_n500_ch64"],
    }

    n_cols = len(panels)
    fig, axes = plt.subplots(len(sigmas), n_cols, figsize=(13.5, 4.2))
    if len(sigmas) == 1:
        axes = np.array([axes])

    for r, sigma in enumerate(sigmas):
        hr_path = os.path.join(data_root, "crops", "HR", f"{img_id}.png")
        lr_path = os.path.join(data_root, "crops", lr_kind(scale, sigma), f"{img_id}.png")
        for c, (title, method, settings) in enumerate(panels):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if title == "HR":
                path = hr_path
            elif title == "LR":
                path = lr_path
            elif title == "DIP":
                path = _find_sr(
                    outputs_root, protocol, "dip", dip_by_sigma[sigma] + settings, scale, sigma, img_id
                )
            else:
                # gan_na is stored under method gan_l1 with setting gan_na in some runs,
                # or method name gan_l1 / gan — try both.
                path = _find_sr(outputs_root, protocol, method, settings, scale, sigma, img_id)
                if path is None and method == "gan_l1" and title == "gan_na":
                    path = _find_sr(
                        outputs_root, protocol, "gan", ["gan_na", "noise_aware"], scale, sigma, img_id
                    )
            if path is None or not os.path.isfile(path):
                ax.set_facecolor("#ddd")
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            else:
                ax.imshow(_read_rgb(path))
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(rf"$\sigma={sigma}$", fontsize=10)

    fig.suptitle(f"Image {img_id}: noise qualitative comparison", fontsize=11, y=1.02)
    fig.tight_layout(w_pad=0.15, h_pad=0.25)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"qual_noise_{img_id}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument(
        "--which",
        default="noise_curves",
        choices=["noise_curves", "dip_noise_curves", "qual_noise", "all"],
    )
    ap.add_argument("--protocol", default="S20")
    ap.add_argument("--dip_curves", default=None, help="folder of DIP noise curves")
    ap.add_argument("--data", default=os.environ.get("AVAI_DATA", "data/prepared"))
    ap.add_argument("--outputs", default="outputs", help="eval.py output root")
    ap.add_argument("--img_id", default="0801")
    args = ap.parse_args()

    if args.which in ("noise_curves", "all"):
        noise_curves(args.results, args.out, protocol=args.protocol)
    if args.which in ("dip_noise_curves", "all") and args.dip_curves:
        dip_noise_curves(args.dip_curves, args.out)
    if args.which in ("qual_noise", "all"):
        qual_noise(args.data, args.outputs, args.out, img_id=args.img_id, protocol=args.protocol)


if __name__ == "__main__":
    main()
