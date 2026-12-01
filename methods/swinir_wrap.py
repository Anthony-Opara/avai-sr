"""SwinIR inference wrapper (official repo under external/SwinIR)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
_SWINIR_ROOT = _REPO / "external" / "SwinIR"
_DEFAULT_CKPT = (
    Path(os.environ.get("AVAI_DRIVE", "/content/drive/MyDrive/avai"))
    / "ckpt"
    / "swinir"
    / "001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth"
)
WEIGHT_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "001_classicalSR_DIV2K_s48w8_SwinIR-M_x8.pth"
)


def _ensure_swinir_on_path():
    root = str(_SWINIR_ROOT)
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"SwinIR repo not found at {root}. Clone it:\n"
            "  git clone https://github.com/JingyunLiang/SwinIR.git external/SwinIR\n"
            "  git -C external/SwinIR checkout 6545850fbf8df298df73d81f3e8cba638787c8bd"
        )
    if root not in sys.path:
        sys.path.insert(0, root)


def build_swinir(scale=8, img_size=48):
    """Classical SwinIR-M matching the official ×8 checkpoint."""
    _ensure_swinir_on_path()
    from models.network_swinir import SwinIR

    return SwinIR(
        upscale=scale,
        in_chans=3,
        img_size=img_size,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )


def download_weights(path=_DEFAULT_CKPT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return path
    import urllib.request

    print(f"downloading SwinIR weights -> {path}")
    urllib.request.urlretrieve(WEIGHT_URL, path)
    return path


def load_swinir(ckpt, scale=8, device=None, strict=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_swinir(scale=scale).to(device)
    try:
        blob = torch.load(ckpt, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(ckpt, map_location=device)
    state = blob["params"] if isinstance(blob, dict) and "params" in blob else blob
    missing, unexpected = net.load_state_dict(state, strict=strict)
    if not strict:
        print(f"SwinIR load strict=False: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  missing (first 8):", missing[:8])
        if unexpected:
            print("  unexpected (first 8):", unexpected[:8])
    net.eval()
    return net


class SwinIRSR:
    """Feed-forward SwinIR for eval.py. Pads LR to a multiple of window_size, then crops back."""

    name = "swinir"
    input_kind = "full"

    def __init__(
        self,
        scale=8,
        ckpt=None,
        tile=None,
        tile_overlap=16,
        device=None,
        cascade_x2=False,
    ):
        if scale not in (8, 16):
            raise ValueError(f"scale must be 8 or 16, got {scale}")
        self.scale = scale
        self.cascade_x2 = cascade_x2 and scale == 16
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.window_size = 8
        self.tile = tile
        self.tile_overlap = tile_overlap

        if ckpt is None:
            ckpt = str(download_weights(_DEFAULT_CKPT))
        model_scale = 8 if self.cascade_x2 else scale
        # ×16 fine-tune: load ×8 weights with strict=False; cascade uses ×8 as-is.
        strict = not (scale == 16 and not self.cascade_x2)
        self.net = load_swinir(ckpt, scale=model_scale, device=self.device, strict=strict)

    @torch.no_grad()
    def __call__(self, lr):
        t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float()
        t = t.to(self.device)
        if self.cascade_x2:
            sr8 = self._infer(t, scale=8)
            sr = F.interpolate(sr8, scale_factor=2, mode="bicubic", align_corners=False, antialias=True)
            out_scale = 16
        else:
            sr = self._infer(t, scale=self.scale)
            out_scale = self.scale
        h, w = lr.shape[:2]
        sr = sr[..., : h * out_scale, : w * out_scale]
        out = sr.clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
        return out.astype(np.float32)

    def _infer(self, img_lq, scale):
        _, _, h_old, w_old = img_lq.size()
        ws = self.window_size
        # Official test script pads to the *next* multiple of window_size, then crops SR.
        h_pad = (h_old // ws + 1) * ws - h_old
        w_pad = (w_old // ws + 1) * ws - w_old
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [2])], 2)[:, :, : h_old + h_pad, :]
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, : w_old + w_pad]

        if self.tile is None:
            return self.net(img_lq)
        return self._tiled(img_lq, scale)

    def _tiled(self, img_lq, scale):
        b, c, h, w = img_lq.size()
        tile = min(self.tile, h, w)
        if tile % self.window_size != 0:
            raise ValueError(f"tile={tile} must be a multiple of window_size={self.window_size}")
        overlap = self.tile_overlap
        stride = tile - overlap
        e = torch.zeros(b, c, h * scale, w * scale, device=img_lq.device, dtype=img_lq.dtype)
        w_map = torch.zeros_like(e)
        h_idx = list(range(0, max(h - tile, 0) + 1, stride))
        if not h_idx or h_idx[-1] != h - tile:
            h_idx.append(max(h - tile, 0))
        w_idx = list(range(0, max(w - tile, 0) + 1, stride))
        if not w_idx or w_idx[-1] != w - tile:
            w_idx.append(max(w - tile, 0))
        for hi in h_idx:
            for wi in w_idx:
                patch = img_lq[..., hi : hi + tile, wi : wi + tile]
                out = self.net(patch)
                e[..., hi * scale : (hi + tile) * scale, wi * scale : (wi + tile) * scale] += out
                w_map[..., hi * scale : (hi + tile) * scale, wi * scale : (wi + tile) * scale] += 1
        return e / w_map.clamp_min(1e-8)
