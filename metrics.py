"""Shared metrics: PSNR-Y, SSIM-Y, LPIPS, PSNR-RGB (after border shave)."""
import numpy as np
from skimage.metrics import structural_similarity


def rgb_to_y(img):
    """ITU-R BT.601 luma of a [0, 1] RGB image (MATLAB rgb2ycbcr range)."""
    return (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2] + 16.0) / 255.0


def shave(img, border):
    return img[border:-border, border:-border] if border > 0 else img


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))


def ssim(a, b):
    return float(
        structural_similarity(
            np.asarray(a, np.float64),
            np.asarray(b, np.float64),
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


class LPIPS:
    def __init__(self, device=None):
        import lpips
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

    def _tensor(self, img):
        t = self.torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).permute(2, 0, 1)[None]
        return t.to(self.device) * 2.0 - 1.0

    def __call__(self, a, b):
        with self.torch.no_grad():
            return float(self.net(self._tensor(a), self._tensor(b)).item())


def evaluate(sr, hr, scale, lpips_fn=None):
    if sr.shape != hr.shape:
        raise ValueError(f"shape mismatch: SR {sr.shape} vs HR {hr.shape}")
    sr, hr = shave(sr, scale), shave(hr, scale)
    y_sr, y_hr = rgb_to_y(sr), rgb_to_y(hr)
    return {
        "psnr_y": psnr(y_sr, y_hr),
        "ssim_y": ssim(y_sr, y_hr),
        "lpips": lpips_fn(sr, hr) if lpips_fn is not None else float("nan"),
        "psnr_rgb": psnr(sr, hr),
    }
