"""Smoke tests for Stage B modules (Discriminator, VGGLoss) without training."""
import torch

from methods.gan_models import Discriminator, Generator, VGGLoss


def test_discriminator_logits():
    d = Discriminator()
    x = torch.randn(2, 3, 192, 192)
    y = d(x)
    assert y.shape == (2, 1)


def test_generator_stage_b_forward():
    g = Generator(scale=8)
    x = torch.randn(1, 3, 24, 24)
    y = g(x)
    assert y.shape == (1, 3, 192, 192)


def test_vgg_loss_positive():
    device = torch.device("cpu")
    vgg = VGGLoss(device=device)
    a = torch.rand(1, 3, 64, 64)
    b = a.clone()
    c = torch.rand(1, 3, 64, 64)
    assert float(vgg(a, b)) < 1e-5
    assert float(vgg(a, c)) > float(vgg(a, b))
