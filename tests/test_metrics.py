import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics import evaluate, psnr, rgb_to_y, shave, ssim  # noqa: E402

rng = np.random.default_rng(0)
IMG = rng.random((64, 48, 3)).astype(np.float32)


def test_psnr_identical_is_inf():
    assert psnr(IMG, IMG) == math.inf


def test_psnr_matches_manual_formula():
    other = np.clip(IMG + rng.normal(0, 0.05, IMG.shape), 0, 1)
    mse = np.mean((IMG.astype(np.float64) - other) ** 2)
    assert psnr(IMG, other) == pytest.approx(10 * np.log10(1 / mse), abs=1e-9)


def test_psnr_known_value():
    a = np.zeros((8, 8))
    assert psnr(a, a + 0.1) == pytest.approx(20.0, abs=1e-9)  # MSE 0.01 -> 20 dB


def test_y_channel_range():
    assert rgb_to_y(np.zeros((1, 1, 3)))[0, 0] == pytest.approx(16 / 255)
    assert rgb_to_y(np.ones((1, 1, 3)))[0, 0] == pytest.approx(235 / 255)


def test_ssim_identical_is_one():
    y = rgb_to_y(IMG)
    assert ssim(y, y) == pytest.approx(1.0, abs=1e-12)


def test_ssim_decreases_with_noise():
    y = rgb_to_y(IMG)
    assert ssim(y, np.clip(y + rng.normal(0, 0.1, y.shape), 0, 1)) < 0.99


def test_shave():
    assert shave(IMG, 8).shape == (48, 32, 3)
    assert shave(IMG, 0).shape == IMG.shape


def test_evaluate_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        evaluate(IMG, IMG[:-1], 8)


def test_lpips_identical_is_zero():
    pytest.importorskip("lpips")
    from metrics import LPIPS

    fn = LPIPS(device="cpu")
    img = rng.random((64, 64, 3)).astype(np.float32)
    assert fn(img, img) < 1e-6
    assert fn(img, np.clip(img + rng.normal(0, 0.2, img.shape), 0, 1).astype(np.float32)) > 0.01
