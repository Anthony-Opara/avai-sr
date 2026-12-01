"""EDSR-style generator (no BN), VGG-style discriminator, and VGG perceptual loss."""
import math

import torch
import torch.nn as nn
import torchvision.models as tvm


class ResBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class Upsampler(nn.Module):
    """log2(scale) stages of conv + PixelShuffle(2)."""

    def __init__(self, scale, channels=64):
        super().__init__()
        n = int(math.log2(scale))
        if 2**n != scale:
            raise ValueError(f"scale must be a power of 2, got {scale}")
        layers = []
        for _ in range(n):
            layers += [nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    def __init__(self, scale=8, n_resblocks=16, channels=64):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(n_resblocks)])
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.up = Upsampler(scale, channels)
        self.tail = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        x = x + self.body_tail(self.body(x))
        x = self.up(x)
        return self.tail(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch, stride=1):
            return [
                nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        layers = [nn.Conv2d(3, 64, 3, padding=1), nn.LeakyReLU(0.2, inplace=True)]
        layers += block(64, 64, stride=2)
        layers += block(64, 128) + block(128, 128, stride=2)
        layers += block(128, 256) + block(256, 256, stride=2)
        layers += block(256, 512) + block(512, 512, stride=2)
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VGGLoss(nn.Module):
    """L1 on VGG-19 conv5_4 features (pre-ReLU), ImageNet-normalised."""

    def __init__(self, device=None):
        super().__init__()
        vgg = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1).features
        # conv5_4 is index 34 (before relu5_4)
        self.slice = nn.Sequential(*list(vgg.children())[:34]).eval()
        for p in self.slice.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.l1 = nn.L1Loss()
        if device is not None:
            self.to(device)

    def forward(self, pred, target):
        pred_f = self.slice((pred - self.mean) / self.std)
        with torch.no_grad():
            target_f = self.slice((target - self.mean) / self.std)
        return self.l1(pred_f, target_f)
