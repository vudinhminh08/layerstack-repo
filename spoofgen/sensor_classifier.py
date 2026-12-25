"""Source-sensor classifier (Section V "Identity and source-sensor separation"; Supplementary S-tab:sensor_signature).

A ResNet-18 (one input channel, trained from scratch, one logit) separates real FVC2004 DB1_A from DB2_A captures. Two
folds by finger (fingers 1-50 / 51-100); each fold trains on all eight impressions of its fingers of both datasets and
scores the generated spoofs of the other fold's source fingers (first impression), three classifier seeds
(seed 100 s + fold). Every image is prepared like the generator inputs (500 ppi, 512 x 512, 2 x_hat - 1) and multiplied
by the finger support of its own source capture; the polarity of the real images is matched to the generated ones by the
sign of the median in-support correlation between source and spoof (CrossMatch Play-Doh, our first generator seed).
Training: Adam (lr 1e-3), batch 32, 30 epochs, BCE loss, random horizontal flip per batch and circular shifts up to
16 px. Sources syn_000..099 = DB1_A fingers 1-100, syn_100..199 = DB2_A fingers 1-100; label DB1 = 0, DB2 = 1.
"""
from __future__ import annotations

import numpy as np

EPOCHS, BATCH, LR, SHIFT, N_SEEDS = 30, 32, 1e-3, 16, 3


def folds(f: int) -> list[int]:
    return list(range(1, 51)) if f == 0 else list(range(51, 101))


def source_index(fingers) -> list[int]:
    return [k - 1 for k in fingers] + [100 + k - 1 for k in fingers]


def labels(idx) -> list[int]:
    return [0 if i < 100 else 1 for i in idx]


def auc(score, y) -> float:
    """AUC (0-1) that a label-1 sample scores higher than a label-0 sample; ties count one half (mean ranks)."""
    s = np.asarray(score, float); y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt); r = ((cum - cnt + 1 + cum) / 2.0)[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_fingers(rng) -> np.ndarray:
    """Resample fingers with replacement within each dataset (100 + 100)."""
    return np.r_[rng.integers(0, 100, 100), 100 + rng.integers(0, 100, 100)]


def masked(x, m) -> np.ndarray:
    return (np.asarray(x, np.float32) * np.asarray(m, bool)).astype(np.float32)


def build_model(device="cuda"):
    import torch.nn as nn
    import torchvision
    m = torchvision.models.resnet18(weights=None, num_classes=1); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    return m.to(device)


def train(Xtr, ytr, seed: int, device="cuda"):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); m = build_model(device); opt = torch.optim.Adam(m.parameters(), LR)
    lossf = nn.BCEWithLogitsLoss(); n = len(Xtr); rng = np.random.default_rng(seed); m.train()
    for _ in range(EPOCHS):
        for b in np.array_split(rng.permutation(n), max(1, n // BATCH)):
            x = torch.from_numpy(Xtr[b].astype(np.float32))[:, None].to(device); y = torch.from_numpy(ytr[b].astype(np.float32)).to(device)
            if rng.random() < 0.5:
                x = x.flip(-1)
            x = torch.roll(x, shifts=(int(rng.integers(-SHIFT, SHIFT + 1)), int(rng.integers(-SHIFT, SHIFT + 1))), dims=(-2, -1))
            opt.zero_grad(); lossf(m(x)[:, 0], y).backward(); opt.step()
    m.eval(); return m


def score(m, X, device="cuda") -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for b in np.array_split(np.arange(len(X)), max(1, len(X) // 64)):
            out.append(m(torch.from_numpy(X[b].astype(np.float32))[:, None].to(device))[:, 0].float().cpu().numpy())
    return np.concatenate(out)
