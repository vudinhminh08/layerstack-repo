"""Compact embedding reader of the representation (Section III-B; Supplementary Section S-IV, Table
S-tab:representation_identity).

Input: the four channels of B, aligned by the finger pose estimated with the published VotingPose model of FLARE and
resampled to 256 x 256 (`aligned_b`), stored as int8 x 127. The reader is a small CNN (0.25 M parameters): four stages
(32, 48, 64, 96 channels), each a stride-2 and a stride-1 3 x 3 convolution with batch norm and GELU, then a 1 x 1
convolution to a dense 12 x 16 x 16 descriptor. Two descriptors are compared by cosine similarity within a mask pooled
from the support channel (`masked_cosine`, as FLARE's FDD score). Training: ArcFace (s = 32, m = 0.3) on about 1,360
fingers of NIST SD301 and SD302 disjoint from every test set, 12,000 steps, batch 64, AdamW (lr 1e-3, weight decay
5e-4), one-cycle schedule (10 % warm-up), gradient clipping at 5, augmentation by rotation up to +-15 degrees and
translation up to +-8 px; the checkpoint with the highest TMR at FMR 1 % on a validation split is kept. Three reader
seeds. The raw-image system uses the same architecture on the aligned image.

The corpus manifests (subjects, splits, pairs of SD301, SD302, FVC and N2N) and the pose estimates are inputs; `evaluate`
returns TMR at FMR 1 %, 0.1 % and 0.01 % per set; `pair_scores` gives the pair scores that scripts/reader_scores.py
writes for scripts/representation_input.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CANVAS, TAR, GRID, NDIM = 512, 256, 16, 12
WIDTHS = {"small": (32, 48, 64, 96)}


def affine_matrix(scale=1.0, theta=0.0, trans=np.zeros(2), trans_2=np.zeros(2)):
    """Affine matrix of the FLARE data pipeline (datasets/FPdataset.py)."""
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) * scale
    t = np.dot(R, trans) + trans_2
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1]])


def pose_transform(pose_xy, theta_deg):
    return affine_matrix(scale=TAR / CANVAS, theta=np.deg2rad(theta_deg), trans=-np.asarray(pose_xy, float),
                         trans_2=np.array([TAR / 2.0, TAR / 2.0]))


def aligned_b(B: np.ndarray, pose) -> np.ndarray:
    """B (4 x 512 x 512) warped by the VotingPose pose (x, y, theta in degrees) to 256 x 256, int8 x 127."""
    import cv2
    T = pose_transform(pose[:2], pose[2])[:2].astype(np.float32)
    w = np.stack([cv2.warpAffine(np.asarray(k, np.float32), T, (TAR, TAR), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) for k in B])
    return np.clip(np.rint(w * 127), -127, 127).astype(np.int8)


def _stage(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class Readout(nn.Module):
    """(C, 256, 256) -> descriptor (12, 16, 16) and a mask average-pooled from the support channel (no parameters)."""

    def __init__(self, in_ch: int, width: str = "small"):
        super().__init__()
        prev, layers = in_ch, []
        for c in WIDTHS[width]:
            layers.append(_stage(prev, c)); prev = c
        self.trunk, self.head, self.pool = nn.Sequential(*layers), nn.Conv2d(prev, NDIM, 1), nn.AvgPool2d(TAR // GRID)

    def forward(self, x, sup):
        return self.head(self.trunk(x)), self.pool(sup).clamp(0, 1)

    def embed(self, x, sup):
        d, m = self(x, sup)
        return F.normalize((d * m).flatten(1), dim=1)


class ArcFace(nn.Module):
    def __init__(self, dim, n_classes, s=32.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, n_classes) * 0.01)
        self.s, self.m = s, m

    def forward(self, z, y):
        cos = (z @ F.normalize(self.W, dim=0)).clamp(-1 + 1e-7, 1 - 1e-7)
        cy = cos.gather(1, y[:, None])
        sy = torch.sqrt((1 - cy ** 2).clamp_min(0))
        tgt = cy * math.cos(self.m) - sy * math.sin(self.m)
        tgt = torch.where(cy > math.cos(math.pi - self.m), tgt, cy - self.m * math.sin(self.m))
        logits = (cos * self.s).scatter(1, y[:, None], tgt * self.s)
        return F.cross_entropy(logits, y)


def augment(t, rng):
    """Rotation in [-15, 15] degrees and translation in [-8, 8] px; no flip."""
    n = t.shape[0]
    a = torch.from_numpy(np.deg2rad(rng.uniform(-15, 15, n))).float().to(t.device)
    s = torch.from_numpy(rng.uniform(-8, 8, (n, 2)) * (TAR / 256) / (TAR / 2)).float().to(t.device)
    th = torch.stack([torch.stack([a.cos(), -a.sin(), s[:, 0]], 1), torch.stack([a.sin(), a.cos(), s[:, 1]], 1)], 1)
    grid = F.affine_grid(th, t.shape, align_corners=False)
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def masked_cosine(d1, m1, d2, m2):
    """Cosine similarity of two sets of descriptors within the product of their masks (FLARE FDD score)."""
    f1 = d1.reshape(len(d1), -1); f2 = d2.reshape(len(d2), -1)
    k1 = np.tile(m1.reshape(len(m1), -1), (1, NDIM)); k2 = np.tile(m2.reshape(len(m2), -1), (1, NDIM))
    x1 = np.sqrt((f1 ** 2 * k1) @ k2.T)
    x2 = np.sqrt(k1 @ (f2 ** 2 * k2).T)
    x12 = (f1 * k1) @ (f2 * k2).T
    return x12 / np.clip(x1 * x2, 1e-3, None)


def dequantize(a) -> np.ndarray:
    """Stored inputs (int8 x 127, as written by `aligned_b`) -> the float inputs of the reader: a / 127, rounded to
    float16 as in the paper's runs; float arrays are taken as already normalized."""
    a = np.asarray(a)
    if a.dtype == np.int8:
        return (a.astype(np.float32) / 127).astype(np.float16).astype(np.float32)
    return a.astype(np.float32)


@torch.no_grad()
def descriptors(net, arr, ch, device, bs=128):
    """arr: (n, C, 256, 256) int8 x 127 or normalized float, channel 0 the support; returns descriptors and masks."""
    net.eval(); D, M = [], []
    for s in range(0, len(arr), bs):
        t = torch.from_numpy(dequantize(arr[s:s + bs])).to(device)
        d, m = net(t[:, ch], t[:, :1])
        D.append(d.float().cpu().numpy()); M.append(m.float().cpu().numpy())
    return np.concatenate(D), np.concatenate(M)


def threshold_at_fmr(impostor, fmr):
    s = np.sort(np.asarray(impostor, float)); k = int(np.floor(fmr * len(s)))
    return float(np.nextafter(s[-k - 1], np.inf))


def train(X, y, Xv, val_pairs, ch, out, seed=0, steps=12000, batch=64, lr=1e-3, eval_every=500, device="cuda"):
    """X: (n, C, 256, 256) int8 x 127 (or normalized float), channel 0 = support; y: class per image; Xv and val_pairs: validation
    images and (i, j, genuine) pairs. Keeps the checkpoint with the best validation TMR at FMR 1 %."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); torch.backends.cudnn.benchmark = True
    C = int(y.max()) + 1
    net = Readout(len(ch)).to(device); head = ArcFace(NDIM * GRID * GRID, C).to(device)
    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    best = -1.0
    for step in range(1, steps + 1):
        b = rng.integers(len(X), size=batch)
        t = augment(torch.from_numpy(dequantize(X[b])).to(device), rng)
        loss = head(net.embed(t[:, ch], t[:, :1]), torch.from_numpy(y[b]).long().to(device))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sch.step()
        if step % eval_every == 0 or step == steps:
            D, M = descriptors(net, Xv, ch, device); net.train()
            S = masked_cosine(D, M, D, M)
            sc = np.array([S[i, j] for i, j, _ in val_pairs]); lab = np.array([g for _, _, g in val_pairs], bool)
            tmr = float(np.mean(sc[lab] >= threshold_at_fmr(sc[~lab], .01)))
            if tmr > best:
                best = tmr
                torch.save(dict(model=net.state_dict(), channels=list(ch), seed=seed, step=step, tmr_val=tmr), out)
    return best


def tmr_at(scores, genuine, fmrs=(0.01, 0.001, 0.0001)) -> dict:
    """TMR at each FMR with the threshold chosen on the impostor scores of the same set."""
    sc = np.asarray(scores, float); g = np.asarray(genuine, bool)
    return {str(f): float(np.mean(sc[g] >= threshold_at_fmr(sc[~g], f))) for f in fmrs}


def load_reader(ckpt: str, device="cuda"):
    """A checkpoint written by `train`: returns the network and its input channels."""
    st = torch.load(ckpt, map_location="cpu")
    net = Readout(len(st["channels"])); net.load_state_dict(st["model"])
    return net.to(device).eval(), list(st["channels"])


def pair_scores(net, X, gen_pairs, imp_pairs, ch, device="cuda"):
    """Masked-cosine scores of the genuine and impostor pairs (probe index, gallery index) of one set."""
    D, M = descriptors(net, X, ch, device)
    S = masked_cosine(D, M, D, M)
    return (np.array([S[i, j] for i, j in gen_pairs], np.float64), np.array([S[i, j] for i, j in imp_pairs], np.float64))


def evaluate(net, arrays: dict, pairs: dict, ch, device="cuda") -> dict:
    """arrays: {set: (n, C, 256, 256) aligned inputs}; pairs: {set: list of (probe index, gallery index, genuine)}.
    Returns {set: {fmr: TMR}} for one reader seed; the table averages three seeds (pooled FVC: all pairs of the seven
    real-sensor subsets together)."""
    out = {}
    for name, X in arrays.items():
        D, M = descriptors(net, X, ch, device)
        S = masked_cosine(D, M, D, M)
        p = pairs[name]
        out[name] = tmr_at([S[i, j] for i, j, _ in p], [g for _, _, g in p])
    return out
