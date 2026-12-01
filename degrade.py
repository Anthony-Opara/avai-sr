"""Noise, x16 construction, and the bicubic downscale used by DIP."""
import numpy as np
from PIL import Image

SIGMAS = (5, 10, 25, 50)
BICUBIC = Image.Resampling.BICUBIC


def load_png(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def read_u8(path):
    return np.asarray(Image.open(path).convert("RGB"))


def to_uint8(img):
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def save_png(img, path):
    arr = img if img.dtype == np.uint8 else to_uint8(img)
    Image.fromarray(arr).save(path)


def pil_resize(img_u8, size_wh):
    return np.asarray(Image.fromarray(img_u8).resize(size_wh, BICUBIC))


def crop_hr(hr, lr_hw, scale):
    h, w = lr_hw
    return hr[: scale * h, : scale * w]


def make_x16(lr8):
    """Even-crop LR8 then bicubic ÷2 (odd sizes would shift relative to HR)."""
    h16, w16 = lr8.shape[0] // 2, lr8.shape[1] // 2
    return pil_resize(np.ascontiguousarray(lr8[: 2 * h16, : 2 * w16]), (w16, h16))


def noise_seed(img_id, sigma, on_lr16=False):
    return int(img_id) * 100 + sigma + (1_000_000 if on_lr16 else 0)


def add_noise(img, sigma, seed):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma / 255.0, img.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def bicubic_down(x, scale):
    import torch.nn.functional as F

    return F.interpolate(x, scale_factor=1.0 / scale, mode="bicubic", antialias=True, align_corners=False)
