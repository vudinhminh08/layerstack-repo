"""Unified conditional spoof generator G and discriminator D (Sections III-C and III-D).

G(B, m): B (4 x 512 x 512) and a sensor-material code m -> one-channel spoof in [-1, 1] (bright ridges).
  Encoder: 3x3 conv to 48 channels, two stride-2 convolutions (96, 192); downsampling by four keeps at least
  three pixels per ridge period. Decoder: three SPADE residual blocks (192, 96, 48) with nearest-neighbour
  upsampling and encoder skips. The SPADE modulation input at each level is [B resized to that level || e_m],
  e_m a learned 64-dimensional material embedding tiled over the grid. Learned-scale Gaussian noise is injected
  in the blocks of the two finest levels; none at the coarsest level. A 3x3 convolution and tanh give the output.
  3.41 M parameters for all seven combinations.
D(x, m): two-scale PatchGAN with spectral normalization and projection conditioning on m.

Module names match the checkpoints of the paper, so `load_generator` reads them directly.
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F

MATERIALS = ("cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue")
NOISE_SEED = 20261016


# ---------------------------------------------------------------- SPADE blocks
class SPADE(nn.Module):
    """Spatially-adaptive denormalization: gamma(M) * (h - mu) / sigma + beta(M) (instance statistics)."""

    def __init__(self, norm_ch: int, mod_ch: int, hidden: int = 64, ks: int = 3):
        super().__init__()
        self.norm = nn.InstanceNorm2d(norm_ch, affine=False)
        pw = ks // 2
        self.shared = nn.Sequential(nn.Conv2d(mod_ch, hidden, ks, padding=pw), nn.ReLU(True))
        self.gamma = nn.Conv2d(hidden, norm_ch, ks, padding=pw)
        self.beta = nn.Conv2d(hidden, norm_ch, ks, padding=pw)

    def forward(self, x, mod):
        mod = F.interpolate(mod, size=x.shape[-2:], mode="nearest")
        h = self.shared(mod)
        return self.norm(x) * (1 + self.gamma(h)) + self.beta(h)


class SPADEResBlk(nn.Module):
    def __init__(self, cin: int, cout: int, mod_ch: int):
        super().__init__()
        cmid = min(cin, cout)
        self.n0, self.c0 = SPADE(cin, mod_ch), nn.Conv2d(cin, cmid, 3, padding=1)
        self.n1, self.c1 = SPADE(cmid, mod_ch), nn.Conv2d(cmid, cout, 3, padding=1)
        self.learned_sc = cin != cout
        if self.learned_sc:
            self.ns = SPADE(cin, mod_ch)
            self.cs = nn.Conv2d(cin, cout, 1, bias=False)
        self.act = nn.LeakyReLU(0.2, True)

    def forward(self, x, mod):
        sc = self.cs(self.act(self.ns(x, mod))) if self.learned_sc else x
        h = self.c0(self.act(self.n0(x, mod)))
        h = self.c1(self.act(self.n1(h, mod)))
        return h + sc


class SPADEResBlkNoise(SPADEResBlk):
    """SPADE residual block with one-channel N(0, 1) noise added after each SPADE, before the activation, scaled
    per channel by a learned factor (initialized to 0). The shortcut receives no noise."""

    def __init__(self, cin: int, cout: int, mod_ch: int):
        super().__init__(cin, cout, mod_ch)
        self.g0 = nn.Parameter(torch.zeros(cin))
        self.g1 = nn.Parameter(torch.zeros(min(cin, cout)))

    def forward(self, x, mod, noise):
        n0, n1 = noise
        sc = self.cs(self.act(self.ns(x, mod))) if self.learned_sc else x
        h = self.c0(self.act(self.n0(x, mod) + self.g0[None, :, None, None] * n0))
        h = self.c1(self.act(self.n1(h, mod) + self.g1[None, :, None, None] * n1))
        return h + sc


def _down(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.InstanceNorm2d(cout), nn.LeakyReLU(0.2, True))


# ---------------------------------------------------------------- generator
class Generator(nn.Module):
    downsample_factor = 4

    def __init__(self, n_materials: int = len(MATERIALS), b_ch: int = 4, base: int = 48, zdim: int = 64):
        super().__init__()
        self.n_materials = n_materials
        self.mat_emb = nn.Embedding(n_materials, zdim)
        mod_ch = b_ch + zdim
        c1, c2, c3 = base, base * 2, base * 4
        self.enc0 = nn.Sequential(nn.Conv2d(b_ch, c1, 3, padding=1), nn.LeakyReLU(0.2, True))
        self.enc1 = _down(c1, c2)                  # /2
        self.enc2 = _down(c2, c3)                  # /4
        self.dec2 = SPADEResBlk(c3, c3, mod_ch)    # coarsest level: no noise
        self.dec1 = SPADEResBlkNoise(c3 + c2, c2, mod_ch)
        self.dec0 = SPADEResBlkNoise(c2 + c1, c1, mod_ch)
        self.out = nn.Conv2d(c1, 1, 3, padding=1)

    def _mod(self, B, z, size):
        b = B if B.shape[-2:] == size else F.interpolate(B, size=size, mode="area")
        m = z[:, :, None, None].expand(-1, -1, *size)
        return torch.cat([b, m], 1)

    @staticmethod
    def noise_shapes(hw) -> list[tuple[int, int]]:
        h, w = int(hw[0]), int(hw[1])
        s1 = ((h - 2) // 2 + 1, (w - 2) // 2 + 1)
        return [s1, s1, (h, w), (h, w)]

    def noise_from_seeds(self, seeds: list[int], hw, device) -> list[torch.Tensor]:
        """Noise drawn per image from its own seed, so a rendered image does not depend on its batch."""
        out = [[] for _ in range(4)]
        for sd in seeds:
            g = torch.Generator().manual_seed(int(sd))
            for i, s in enumerate(self.noise_shapes(hw)):
                out[i].append(torch.randn(1, 1, *s, generator=g))
        return [torch.cat(x).to(device) for x in out]

    def _noise(self, noise, B):
        shapes, n = self.noise_shapes(B.shape[-2:]), B.shape[0]
        if noise is None:                                   # training: fresh sample from the global generator
            return [torch.randn(n, 1, *s, device=B.device, dtype=B.dtype) for s in shapes]
        if isinstance(noise, torch.Generator):
            return [torch.randn(n, 1, *s, generator=noise).to(B) for s in shapes]
        if isinstance(noise, (list, tuple)) and len(noise) == 4:
            return list(noise)
        raise ValueError("noise must be None, a torch.Generator or a list of four tensors")

    def forward(self, B: torch.Tensor, material_id: torch.Tensor, noise=None) -> torch.Tensor:
        nz = self._noise(noise, B)
        z = self.mat_emb(material_id)
        e0 = self.enc0(B)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        h = self.dec2(e2, self._mod(B, z, e2.shape[-2:]))
        h = F.interpolate(h, size=e1.shape[-2:], mode="nearest")
        h = self.dec1(torch.cat([h, e1], 1), self._mod(B, z, e1.shape[-2:]), (nz[0], nz[1]))
        h = F.interpolate(h, size=e0.shape[-2:], mode="nearest")
        h = self.dec0(torch.cat([h, e0], 1), self._mod(B, z, e0.shape[-2:]), (nz[2], nz[3]))
        return torch.tanh(self.out(F.leaky_relu(h, 0.2)))


def noise_seed(finger: str, material: str, sample: int = 0, seed: int = NOISE_SEED) -> int:
    """Deterministic noise seed of one rendered spoof: sha256("finger|material|sample|seed")."""
    return int(hashlib.sha256(f"{finger}|{material}|{sample}|{seed}".encode()).hexdigest(), 16) % (2 ** 63)


def load_generator(path: str, device="cpu", ema: bool = True) -> tuple[Generator, dict]:
    """Generator from a training checkpoint (EMA weights by default, as used for every result)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["Gema" if ema else "G"]
    G = Generator(len(ck["materials"]), b_ch=int(sd["enc0.0.weight"].shape[1]))   # input channels from the first layer
    G.load_state_dict(sd)
    return G.to(device).eval(), ck


@torch.no_grad()
def render(G: Generator, B: torch.Tensor, material_id: torch.Tensor, seeds: list[int]) -> torch.Tensor:
    """Spoofs for a batch of B with per-image noise seeds; output clamped to [-1, 1]."""
    noise = G.noise_from_seeds(seeds, B.shape[-2:], B.device)
    return G(B, material_id, noise).clamp(-1, 1)


def to_uint8(x):
    """Generator output in [-1, 1] (bright ridges) -> 8-bit image with dark ridges, as captures:
    255 - floor((x + 1) * 127.5)."""
    import numpy as np
    a = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return 255 - ((a.astype(np.float32) + 1) * 127.5).astype(np.uint8)


# ---------------------------------------------------------------- discriminator
class NLayerD(nn.Module):
    def __init__(self, cin: int, base: int = 64, n_layers: int = 3):
        super().__init__()
        seq = [[nn.Conv2d(cin, base, 4, 2, 1), nn.LeakyReLU(0.2, True)]]
        c = base
        for _ in range(1, n_layers):
            o = min(c * 2, 512)
            seq.append([nn.Conv2d(c, o, 4, 2, 1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True)])
            c = o
        o = min(c * 2, 512)
        seq.append([nn.Conv2d(c, o, 4, 1, 1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True)])
        seq.append([nn.Conv2d(o, 1, 4, 1, 1)])
        self.blocks = nn.ModuleList([nn.Sequential(*s) for s in seq])


class ProjNLayerD(nn.Module):
    """PatchGAN with projection conditioning (Miyato and Koyama, 2018): logit = conv(h) + <e_m, h> per patch."""

    def __init__(self, cin: int, n_mat: int, base: int = 64, n_layers: int = 3):
        super().__init__()
        self.body = NLayerD(cin, base, n_layers)
        self.embed = nn.Embedding(n_mat, self.body.blocks[-1][0].in_channels)

    def forward(self, x, material_id):
        feats, h = [], x
        for b in self.body.blocks[:-1]:
            h = b(h)
            feats.append(h)
        proj = (h * self.embed(material_id)[:, :, None, None]).sum(1, keepdim=True)
        feats.append(self.body.blocks[-1](h) + F.avg_pool2d(proj, 2, 1))
        return feats                              # last entry is the logit map


class Discriminator(nn.Module):
    """Two scales (full and half resolution), one projection PatchGAN each."""

    def __init__(self, n_mat: int = len(MATERIALS), cin: int = 1, n_scales: int = 2):
        super().__init__()
        self.nets = nn.ModuleList([ProjNLayerD(cin, n_mat) for _ in range(n_scales)])

    def forward(self, x, material_id):
        return [net(x if i == 0 else F.avg_pool2d(x, 2 ** i, 2 ** i), material_id) for i, net in enumerate(self.nets)]


def build_discriminator(n_materials: int = len(MATERIALS)) -> Discriminator:
    """Discriminator with spectral normalization on every convolution and embedding."""
    D = Discriminator(n_materials)
    for mod in list(D.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, (nn.Conv2d, nn.Embedding)):
                setattr(mod, name, nn.utils.spectral_norm(child))
    return D
