"""Dataset splits, evaluation crops, and paths into the prepared data folder."""
import os
import random

import numpy as np

from degrade import add_noise, read_u8


def _ids(first, last):
    return [f"{i:04d}" for i in range(first, last + 1)]


TRAIN_IDS = _ids(1, 750)
VAL_IDS = _ids(751, 800)
TEST_IDS = _ids(801, 900)  # official DIV2K validation; test HR is not public
S20_IDS = TEST_IDS[::5]
S10_IDS = S20_IDS[:10]
DIP_VAL_IDS = ["0751", "0761", "0771"]
CROP_IDS = S20_IDS + DIP_VAL_IDS

CROP_LR16 = 32  # eval crop in LR16 px -> 64 LR8, 512 HR
SUB_HR = 480  # training tile in HR px -> 60 LR8, 30 LR16

FACTOR = {"HR": 16, "LR8": 2, "LR16": 1}  # relative to LR16
PATCH_HR = 192
PATCH_LR8 = 24
PATCH_LR16 = 12


def lr_kind(scale, sigma=0):
    return f"LR{scale}" + (f"_sigma{sigma}" if sigma else "")


def factor(kind):
    return FACTOR[kind.split("_")[0]]


def crop_origin(h8, w8):
    """Top-left of the centred eval crop, in LR16 pixels."""
    h16, w16 = h8 // 2, w8 // 2
    return h16 // 2 - CROP_LR16 // 2, w16 // 2 - CROP_LR16 // 2


def crop_slices(a, b, f):
    size = CROP_LR16 * f
    return slice(a * f, a * f + size), slice(b * f, b * f + size)


class Layout:
    def __init__(self, root):
        self.root = root

    def full(self, kind, img_id):
        return os.path.join(self.root, "full", kind, f"{img_id}.png")

    def crop(self, kind, img_id):
        return os.path.join(self.root, "crops", kind, f"{img_id}.png")

    def coords(self):
        return os.path.join(self.root, "crops", "coords.json")

    def sub(self, kind, name):
        return os.path.join(self.root, "sub", kind, name)

    def sub_dir(self, kind):
        return os.path.join(self.root, "sub", kind)


def _augment_pair(hr, lr, rng):
    if rng.random() < 0.5:
        hr = np.flip(hr, axis=1).copy()
        lr = np.flip(lr, axis=1).copy()
    if rng.random() < 0.5:
        hr = np.flip(hr, axis=0).copy()
        lr = np.flip(lr, axis=0).copy()
    k = int(rng.integers(0, 4))
    if k:
        hr = np.rot90(hr, k, axes=(0, 1)).copy()
        lr = np.rot90(lr, k, axes=(0, 1)).copy()
    return hr, lr


class SubImagePairs:
    """Random aligned HR/LR patches from prepared 480² sub-images (float32 CHW in [0, 1])."""

    def __init__(
        self,
        root,
        scale=8,
        patch_lr=None,
        noise_aware=False,
        sigma_max=50,
        augment=True,
        seed=0,
    ):
        self.layout = Layout(root)
        self.scale = scale
        self.patch_lr = patch_lr if patch_lr is not None else (PATCH_LR8 if scale == 8 else PATCH_LR16)
        self.patch_hr = self.patch_lr * scale
        self.noise_aware = noise_aware
        self.sigma_max = sigma_max
        self.augment = augment
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        lr_dir = f"LR{scale}"
        self.pairs = []
        for name in sorted(os.listdir(self.layout.sub_dir("HR"))):
            hr_path = self.layout.sub("HR", name)
            lr_path = self.layout.sub(lr_dir, name)
            if os.path.isfile(lr_path):
                self.pairs.append((hr_path, lr_path))
        if not self.pairs:
            raise FileNotFoundError(f"no sub-image pairs under {self.layout.sub_dir('HR')}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hr_path, lr_path = self.pairs[idx]
        hr = read_u8(hr_path)
        lr = read_u8(lr_path)
        max_y = lr.shape[0] - self.patch_lr
        max_x = lr.shape[1] - self.patch_lr
        y = self.rng.randint(0, max_y) if max_y > 0 else 0
        x = self.rng.randint(0, max_x) if max_x > 0 else 0
        lr_c = lr[y : y + self.patch_lr, x : x + self.patch_lr]
        hr_c = hr[
            y * self.scale : (y + self.patch_lr) * self.scale,
            x * self.scale : (x + self.patch_lr) * self.scale,
        ]
        if self.augment:
            hr_c, lr_c = _augment_pair(hr_c, lr_c, self.np_rng)

        hr_f = hr_c.astype(np.float32) / 255.0
        lr_f = lr_c.astype(np.float32) / 255.0
        if self.noise_aware:
            sigma = float(self.np_rng.uniform(0.0, self.sigma_max))
            seed = (idx * 1009 + int(sigma * 10)) % (2**31 - 1)
            lr_f = add_noise(lr_f, sigma, seed)

        return (
            np.ascontiguousarray(lr_f.transpose(2, 0, 1)),
            np.ascontiguousarray(hr_f.transpose(2, 0, 1)),
        )

