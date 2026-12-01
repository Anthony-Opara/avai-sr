"""Deep Image Prior for SR: fit an untrained skip net so bicubic(f(z)) matches the LR image."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from degrade import bicubic_down

INPUT_DEPTH = 32
DEFAULT_CHANNELS = 128
LR = 0.01
REG_NOISE_STD = 0.05
DEFAULT_SEED = 0

_DIP_LAB = Path(__file__).resolve().parents[1] / "external" / "dip-lab"


def _import_skip():
    if not (_DIP_LAB / "models" / "skip.py").is_file():
        raise FileNotFoundError(
            "UoB DIP lab not found. Clone it first:\n"
            "  git clone https://github.com/UoB-CS-AVAI/"
            "Week2-train-Deep-Neural-Network-to-denoise-image.git external/dip-lab\n"
            "  git -C external/dip-lab checkout 7473152521fd1ed01a802e3e7dcd7ab8e950265c"
        )
    root = str(_DIP_LAB)
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.skip import skip

    return skip


def get_noise(input_depth, spatial_hw, device, var=0.1):
    """Uniform noise input, matching Ulyanov get_noise(..., INPUT='noise')."""
    h, w = spatial_hw
    return torch.empty(1, input_depth, h, w, device=device).uniform_() * var


def build_net(channels=DEFAULT_CHANNELS, device=None):
    skip = _import_skip()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = skip(
        INPUT_DEPTH,
        3,
        [channels] * 5,
        [channels] * 5,
        [4] * 5,
        upsample_mode="bilinear",
        need_sigmoid=True,
        pad="reflection",
        act_fun="LeakyReLU",
    )
    return net.to(device)


def _to_torch_lr(lr, device):
    t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float()
    return t.to(device)


def _to_numpy_img(t):
    arr = t.detach().float().cpu().numpy()[0].transpose(1, 2, 0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def run_dip(
    lr,
    scale,
    n_iter,
    hr=None,
    log_every=50,
    channels=DEFAULT_CHANNELS,
    seed=DEFAULT_SEED,
    device=None,
    reg_noise_std=REG_NOISE_STD,
    lr_adam=LR,
):
    """Fit one DIP run. Returns (sr, history). Pass hr only when logging oracle PSNR on val."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    h, w = lr.shape[:2]
    hr_h, hr_w = h * scale, w * scale
    if hr_h % 32 or hr_w % 32:
        raise ValueError(f"HR size {hr_h}x{hr_w} must be divisible by 32 for the skip net")

    net = build_net(channels, device)
    opt = torch.optim.Adam(net.parameters(), lr=lr_adam)
    mse = nn.MSELoss()

    y = _to_torch_lr(lr, device)
    z = get_noise(INPUT_DEPTH, (hr_h, hr_w), device).detach()
    z_saved = z.clone()
    noise = z.clone()

    history = {"iter": [], "loss": [], "psnr_y": []}
    psnr_fn = rgb_to_y = None
    if hr is not None:
        from metrics import psnr as psnr_fn, rgb_to_y

    net.train()
    for i in range(n_iter):
        opt.zero_grad(set_to_none=True)
        if reg_noise_std > 0:
            z = z_saved + noise.normal_() * reg_noise_std
        out_hr = net(z)
        out_lr = bicubic_down(out_hr, scale)
        if out_lr.shape[-2:] != y.shape[-2:]:
            out_lr = out_lr[..., : y.shape[-2], : y.shape[-1]]
        loss = mse(out_lr, y)
        loss.backward()
        opt.step()

        if (i % log_every == 0) or (i + 1 == n_iter):
            history["iter"].append(i)
            history["loss"].append(float(loss.item()))
            if hr is not None:
                out_np = _to_numpy_img(out_hr)
                history["psnr_y"].append(float(psnr_fn(rgb_to_y(out_np), rgb_to_y(hr))))

    with torch.no_grad():
        # Clean z (no reg-noise), as in the DIP SR notebook.
        sr = _to_numpy_img(net(z_saved))

    return sr, history


class DIP:
    """eval.py wrapper; runs on evaluation crops."""

    name = "dip"
    input_kind = "crop"

    def __init__(
        self,
        scale,
        n_iter=3000,
        channels=DEFAULT_CHANNELS,
        seed=DEFAULT_SEED,
        curve_dir=None,
        device=None,
    ):
        self.scale = scale
        self.n_iter = n_iter
        self.channels = channels
        self.seed = seed
        self.curve_dir = curve_dir
        self.device = device
        self.last_history = None
        self._img_id = None  # set by eval when saving curves

    def __call__(self, lr):
        sr, history = run_dip(
            lr,
            scale=self.scale,
            n_iter=self.n_iter,
            channels=self.channels,
            seed=self.seed,
            device=self.device,
        )
        self.last_history = history
        if self.curve_dir and self._img_id is not None:
            os.makedirs(self.curve_dir, exist_ok=True)
            path = os.path.join(self.curve_dir, f"{self._img_id}.npz")
            np.savez(path, **{k: np.asarray(v) for k, v in history.items()})
        return sr
