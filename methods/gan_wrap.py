"""Load a trained generator checkpoint for eval (`gan_l1` / `gan`)."""
import numpy as np
import torch

from methods.gan_models import Generator


class GANSR:
    input_kind = "full"

    def __init__(self, scale, ckpt, name="gan_l1", device=None):
        if not ckpt:
            raise ValueError(f"--ckpt is required for method {name}")
        self.name = name
        self.scale = scale
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Generator(scale=scale).to(self.device)
        try:
            blob = torch.load(ckpt, map_location=self.device, weights_only=False)
        except TypeError:
            blob = torch.load(ckpt, map_location=self.device)
        state = blob["g"] if isinstance(blob, dict) and "g" in blob else blob
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def __call__(self, lr):
        t = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1)[None])).float()
        t = t.to(self.device)
        sr = self.net(t).clamp(0, 1).cpu().numpy()[0].transpose(1, 2, 0)
        return sr.astype(np.float32)
