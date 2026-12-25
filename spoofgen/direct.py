"""Direct rendering from B, without a learned generator (Section IV-E "Why Learn, and at What Cost"; Supplementary
Section S-XII "Learned generation versus direct rendering").

The reference ridge image decoded from B (Eq. ridge_decode), mapped to [-1, 1], is used as the spoof image. Its
intensities inside the support are matched to those of the live images by one monotonic look-up table shared by all
fingers of the domain (fitted on the pooled in-support pixels of the decoded images and of the corresponding live
images, 512 bins on [-1, 1]); outside the support, each image keeps the background of its own live image, so that the
two classes cannot be separated by the background. No per-finger live information enters the support.
"""
from __future__ import annotations

import numpy as np

from .extractor import ridge_image

N_BIN = 512


def matching_lut(source, target, n_bin: int = N_BIN) -> np.ndarray:
    """Monotonic LUT on a uniform grid of [-1, 1] mapping the distribution of `source` to that of `target`."""
    x = np.asarray(source, np.float64).ravel(); y = np.asarray(target, np.float64).ravel()
    grid = np.linspace(-1.0, 1.0, n_bin)
    p = np.searchsorted(np.sort(x), grid, side="right") / x.size
    return np.quantile(y, np.clip(p, 0.0, 1.0)).astype(np.float32)


def apply_lut(x, lut, mask=None) -> np.ndarray:
    v = np.asarray(x, np.float32)
    grid = np.linspace(-1.0, 1.0, len(lut), dtype=np.float32)
    y = np.interp(np.clip(v, -1.0, 1.0), grid, np.asarray(lut, np.float32)).astype(np.float32)
    return y if mask is None else np.where(np.asarray(mask, bool), y, v).astype(np.float32)


def render_domain(Bs: list, lives: list) -> list:
    """Direct renderings of one domain. Bs: B of each source finger; lives: its prepared live image in [-1, 1]."""
    sups = [np.asarray(b, np.float32)[0] > 0.5 for b in Bs]
    raw = [(2.0 * ridge_image(b) - 1.0).astype(np.float32) for b in Bs]
    lut = matching_lut(np.concatenate([t[s] for t, s in zip(raw, sups)]),
                       np.concatenate([np.asarray(l, np.float32)[s] for l, s in zip(lives, sups)]))
    return [np.where(s, apply_lut(t, lut, s), np.asarray(l, np.float32)).astype(np.float32) for t, l, s in zip(raw, lives, sups)]
