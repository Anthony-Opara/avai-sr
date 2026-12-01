"""Generator output must be exactly scale × the LR spatial size."""
import torch

from methods.gan_models import Discriminator, Generator


def test_generator_x8_and_x16_shapes():
    for scale, lr in ((8, 24), (16, 12)):
        g = Generator(scale=scale)
        x = torch.randn(2, 3, lr, lr)
        y = g(x)
        assert y.shape == (2, 3, lr * scale, lr * scale)


def test_discriminator_forward():
    d = Discriminator()
    x = torch.randn(2, 3, 192, 192)
    logits = d(x)
    assert logits.shape == (2, 1)
