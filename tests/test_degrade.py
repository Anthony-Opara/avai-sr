import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import CROP_LR16, S10_IDS, S20_IDS, TEST_IDS, crop_origin, crop_slices, factor, lr_kind  # noqa: E402
from degrade import add_noise, crop_hr, make_x16, noise_seed  # noqa: E402

rng = np.random.default_rng(0)


def test_noise_is_deterministic_and_has_right_std():
    img = np.full((256, 256, 3), 0.5, np.float32)
    a = add_noise(img, 25, noise_seed("0801", 25))
    b = add_noise(img, 25, noise_seed("0801", 25))
    assert np.array_equal(a, b)
    assert np.std(a - img) == pytest.approx(25 / 255, rel=0.02)
    assert a.min() >= 0 and a.max() <= 1


def test_noise_seeds_differ_by_image_sigma_and_scale():
    seeds = {noise_seed(i, s) for i in TEST_IDS for s in (5, 10, 25, 50)}
    assert len(seeds) == 400
    assert noise_seed("0801", 25, on_lr16=True) not in seeds


def test_make_x16_sizes_for_odd_lr8():
    lr8 = rng.integers(0, 256, (169, 255, 3), dtype=np.uint8)
    assert make_x16(lr8).shape == (84, 127, 3)


def test_crop_hr_is_top_left():
    hr = rng.random((1356, 2040, 3))
    out = crop_hr(hr, (169, 255), 8)
    assert out.shape == (1352, 2040, 3)
    assert np.array_equal(out, hr[:1352])


def test_crop_slices_align_across_scales():
    a, b = crop_origin(169, 255)
    ys16, xs16 = crop_slices(a, b, factor("LR16"))
    ys8, _ = crop_slices(a, b, factor("LR8_sigma25"))
    ys_hr, xs_hr = crop_slices(a, b, factor("HR"))
    assert ys16.stop - ys16.start == CROP_LR16
    assert ys8.start == 2 * ys16.start and ys_hr.start == 16 * ys16.start
    assert xs_hr.stop - xs_hr.start == 512
    assert xs_hr.stop <= 16 * (255 // 2)


def test_subsets():
    assert len(S20_IDS) == 20 and S20_IDS[0] == "0801" and S20_IDS[-1] == "0896"
    assert S10_IDS == S20_IDS[:10]
    assert lr_kind(8) == "LR8" and lr_kind(16, 25) == "LR16_sigma25"
