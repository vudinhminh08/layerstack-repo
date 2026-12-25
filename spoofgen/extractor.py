"""Closed-form extractor of the four-channel representation B (Section III-B; Supplementary Section S-II).

B = [B_supp, B_conf, B_cos, B_sin] in R^{4 x H x W}, computed from a grayscale fingerprint image at 500 ppi in a
512 x 512 frame, scaled to [0, 1] with ridges as high intensity. Every parameter is fixed and derived from the
admissible ridge period of 0.40-0.65 mm (7.9-12.8 px at 500 ppi); see Table S-tab:extractor.

The extractor has no learned parameters. `encode_image` handles the geometric preparation (inversion, resampling
to 500 ppi, 512 x 512 frame centred on the finger) and `extract_b` computes the four channels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import _phase, _ridge

CANVAS = 512
TARGET_PPI = 500.0
CHANNELS = ("support", "confidence", "cos", "sin")


@dataclass(frozen=True)
class Frame:
    """Placement of a resampled image in the 512 x 512 frame."""
    scale: float
    y0: int
    x0: int
    pad_y: int
    pad_x: int
    canvas: int


@dataclass
class Prepared:
    """Image in the extractor's input convention and its ridge support mask."""
    x_hat: np.ndarray       # float32 HxW in [0, 1], ridges high
    support: np.ndarray     # bool HxW
    frame: Frame


def to_signal(img_u8: np.ndarray, ridges_dark: bool = True) -> np.ndarray:
    """8-bit capture -> float signal with ridges high (captures have dark ridges)."""
    img = np.asarray(img_u8, np.float32)
    return (255.0 - img) if ridges_dark else img


def _resample(sig: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return sig.astype(np.float32)
    h, w = sig.shape
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(sig.astype(np.float32), size, interpolation=interp)


def _frame_from_mask(mask: np.ndarray, scale: float, canvas: int) -> Frame:
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    half = canvas // 2
    if h >= canvas:
        y0 = int(np.clip(cy - half, 0, h - canvas)); pad_y = 0
    else:
        y0 = 0; pad_y = (canvas - h) // 2
    if w >= canvas:
        x0 = int(np.clip(cx - half, 0, w - canvas)); pad_x = 0
    else:
        x0 = 0; pad_x = (canvas - w) // 2
    return Frame(scale=scale, y0=y0, x0=x0, pad_y=pad_y, pad_x=pad_x, canvas=canvas)


def _apply_frame(arr: np.ndarray, frame: Frame, fill=0.0) -> np.ndarray:
    c = frame.canvas
    out = np.full((c, c), fill, arr.dtype)
    crop = arr[frame.y0:frame.y0 + c, frame.x0:frame.x0 + c]
    h, w = crop.shape
    h = min(h, c - frame.pad_y); w = min(w, c - frame.pad_x)
    out[frame.pad_y:frame.pad_y + h, frame.pad_x:frame.pad_x + w] = crop[:h, :w]
    return out


def prepare(sig: np.ndarray, ppi: float, canvas: int = CANVAS) -> Prepared:
    """Resample a ridges-high signal (0-255) to 500 ppi, find the support and place it in the 512 x 512 frame."""
    scale = TARGET_PPI / float(ppi)
    rs = _resample(np.asarray(sig, np.float32), scale)
    mask = _ridge.segment(rs, TARGET_PPI)
    frame = _frame_from_mask(mask, scale, canvas)
    x = _apply_frame(rs, frame, fill=0.0)
    x_hat = np.clip(x / 255.0, 0.0, 1.0).astype(np.float32)
    support = _apply_frame(mask.astype(np.uint8), frame, fill=0).astype(bool)
    return Prepared(x_hat=x_hat, support=support, frame=frame)


def extract_b(x_hat: np.ndarray, support: np.ndarray | None = None, ppi: float = TARGET_PPI) -> np.ndarray:
    """Four-channel representation B (float32, 4 x H x W) of a prepared image.

    support: ridge support mask; computed from `x_hat` when None (local standard deviation at ridge scale,
    morphological closing and opening). Each channel is multiplied by the support.
    """
    x = np.asarray(x_hat, np.float32)
    sig = x * 255.0
    mask = _ridge.segment(sig, ppi) if support is None else np.asarray(support).astype(bool)
    if mask.sum() < 64:
        mask = np.ones_like(mask)
    theta, coh = _ridge.orientation_field(sig, ppi)
    freq = _ridge.ridge_frequency(sig, theta, ppi)
    psi, pc = _phase.demodulate(sig, mask, ppi, freq=freq)

    p_lo, p_hi = _ridge.ridge_period_px(ppi)
    f_min, f_max = 1.0 / p_hi, 1.0 / p_lo
    freq_valid = (freq >= f_min * 0.8) & (freq <= f_max * 1.25) & mask
    conf = np.clip(coh * (0.5 + 0.5 * freq_valid), 0.0, 1.0)      # coh, or 0.5 coh outside the admissible range

    m = mask.astype(np.float32)
    return np.stack([m, conf * m, pc * np.cos(psi) * m, pc * np.sin(psi) * m]).astype(np.float32)


def encode_image(img_u8: np.ndarray, ppi: float, ridges_dark: bool = True) -> tuple[np.ndarray, Prepared]:
    """8-bit capture at `ppi` -> (B, prepared image). B is float32 here; it is stored in float16 (`save_b`)."""
    prep = prepare(to_signal(img_u8, ridges_dark), ppi)
    return extract_b(prep.x_hat, prep.support, TARGET_PPI), prep


def ridge_image(B: np.ndarray, contrast: float = 0.9) -> np.ndarray:
    """Reference ridge image I_ridge(B) = B_supp * (0.5 + 0.45 B_cos), in [0, 1] (Eq. ridge_decode).

    The phase amplitude and angle are read back from (B_cos, B_sin), so p_c cos(psi) = B_cos up to rounding;
    this is the exact computation used to train the generators of the paper.
    """
    B = np.asarray(B, np.float32)
    pcos, psin = B[2], B[3]
    pc = np.hypot(pcos, psin)
    psi = np.arctan2(psin, pcos)
    support = B[0] > 0.5
    x = 0.5 + 0.5 * contrast * pc * np.cos(psi)
    return np.where(support, np.clip(x, 0.0, 1.0), 0.0).astype(np.float32)
