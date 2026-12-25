"""Training objectives (Section III-D): hinge adversarial losses and the structural loss.

Structural loss: an 8-orientation Gabor bank tuned to the 10-pixel ridge period is applied to the generated image
G(B, m) and to the reference ridge image decoded from B. Both images are in the generator's output range [-1, 1]
(the ridge image I_ridge(B) in [0, 1] is mapped as 2 I_ridge - 1). Each response map is divided by its maximum
absolute value over the image, and the mean absolute difference is taken over the support and the 8 orientations.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaborBank(nn.Module):
    """Fixed even Gabor kernels (21 x 21, sigma = 0.55 period, aspect 0.6), zero mean, unit L1 norm."""

    def __init__(self, n_orient: int = 8, period_px: float = 10.0, ksize: int = 21):
        super().__init__()
        ks = ksize | 1
        c = ks // 2
        y, x = np.mgrid[-c:c + 1, -c:c + 1]
        sigma = period_px * 0.55
        w = []
        for k in range(n_orient):
            th = k * np.pi / n_orient
            xr = x * np.cos(th) + y * np.sin(th)
            yr = -x * np.sin(th) + y * np.cos(th)
            g = np.exp(-(xr ** 2 + (0.6 * yr) ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * xr / period_px)
            g -= g.mean()
            w.append(g / (np.abs(g).sum() + 1e-8))
        self.register_buffer("w", torch.tensor(np.stack(w)[:, None], dtype=torch.float32))
        self.pad = c

    def forward(self, x):
        return F.conv2d(x, self.w, padding=self.pad)


class StructuralLoss(nn.Module):
    """L_struct between G(B, m) and the reference ridge image, inside the support."""

    def __init__(self, n_orient: int = 8, period_px: float = 10.0):
        super().__init__()
        self.bank = GaborBank(n_orient, period_px)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, fake, ridge, support):
        a = self.bank(fake)
        b = self.bank(ridge[:, 0:1])
        a = a / (a.abs().amax(dim=(2, 3), keepdim=True) + 1e-6)
        b = b / (b.abs().amax(dim=(2, 3), keepdim=True) + 1e-6)
        m = support.expand_as(a)
        return ((a - b).abs() * m).sum() / (m.sum() + 1e-6)


def d_hinge(real_out, fake_out) -> torch.Tensor:
    """L_D = E[max(0, 1 - D(real))] + E[max(0, 1 + D(fake))], summed over the discriminator scales."""
    loss = 0.0
    for o, p in zip(real_out, fake_out):
        loss = loss + F.relu(1 - o[-1]).mean() + F.relu(1 + p[-1]).mean()
    return loss


def g_adversarial(fake_out) -> torch.Tensor:
    """L_adv = -E[D(G(B, m), m)], summed over the discriminator scales."""
    return -sum(p[-1].mean() for p in fake_out)
