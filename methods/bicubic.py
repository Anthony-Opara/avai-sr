"""Bicubic interpolation baseline."""
import numpy as np

from degrade import pil_resize, to_uint8


class Bicubic:
    name = "bicubic"
    input_kind = "full"

    def __init__(self, scale):
        self.scale = scale

    def __call__(self, lr):
        h, w = lr.shape[:2]
        up = pil_resize(to_uint8(lr), (w * self.scale, h * self.scale))
        return up.astype(np.float32) / 255.0
