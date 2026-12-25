"""Spiral-phase (vortex) demodulation for the phase channels of B (Larkin and Fletcher, 2007).

The kernel V(u, v) = (u + iv) / |(u, v)|, V(0, 0) = 0, is applied to each of four raised-cosine annular bands with
centres spaced geometrically between f_min and f_max (half-width 0.6 f0). The quadrature is the real projection
Re(F^-1[V F{b_k}]); each pixel takes the phase and amplitude of the band nearest to its local ridge frequency, and
the amplitude is compressed as p_c = tanh(A / (median_support(A) + 1e-6)).
"""
from __future__ import annotations

import numpy as np

from . import _ridge as R

N_FREQ_BANDS = 4
BAND_REL_WIDTH = 0.6   # half-width of each band as a fraction of its centre frequency


def _radial_freq_grid(shape):
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return fx, fy, np.hypot(fx, fy)


def _vortex_kernel(shape):
    """exp(i * atan2(ky, kx)); the DC bin (direction undefined) is zeroed."""
    fx, fy, _ = _radial_freq_grid(shape)
    k = np.exp(1j * np.arctan2(fy, fx)).astype(np.complex64)
    k[0, 0] = 0.0
    return k


def _bandpass(rho, f0, rel_width):
    """Raised-cosine annulus in frequency magnitude, centred on f0 (cycles/px)."""
    width = max(f0 * rel_width, 1e-4)
    lo, hi = max(1e-6, f0 - width), f0 + width
    t = np.clip((rho - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    band = 0.5 - 0.5 * np.cos(np.pi * (1.0 - np.abs(2 * t - 1)))
    band[rho < lo * 0.5] = 0.0
    return band.astype(np.float32)


def demodulate(sig, mask, ppi, freq=None, n_bands=N_FREQ_BANDS, rel_width=BAND_REL_WIDTH):
    """Spiral-phase demodulation of a ridges-high signal.

    sig : float32 HxW, ridges high; mask : bool HxW support; freq : local ridge frequency (cycles/px).
    Returns (psi, pc): wrapped phase in (-pi, pi] and compressed amplitude in [0, 1), both 0 outside the mask.
    """
    f = np.asarray(sig, np.float32)
    mask = np.asarray(mask, bool)
    f = f - float(f[mask].mean() if mask.any() else f.mean())
    h, w = f.shape
    if freq is None:
        theta, _ = R.orientation_field(f, ppi)
        freq = R.ridge_frequency(f, theta, ppi)

    p_lo, p_hi = R.ridge_period_px(ppi)
    f_lo, f_hi = 1.0 / p_hi, 1.0 / p_lo
    centers = np.geomspace(f_lo, f_hi, n_bands)
    log_edges = (np.log(centers[:-1]) + np.log(centers[1:])) / 2.0
    band_idx = np.searchsorted(log_edges, np.log(np.clip(freq, f_lo, f_hi)))

    F = np.fft.fft2(f)
    vortex = _vortex_kernel((h, w))
    _, _, rho = _radial_freq_grid((h, w))

    band_psi = np.zeros((n_bands, h, w), np.float32)
    band_amp = np.zeros((n_bands, h, w), np.float32)
    for k, f0 in enumerate(centers):
        bp = _bandpass(rho, f0, rel_width)
        band = np.fft.ifft2(F * bp)          # ~ b * cos(psi), real bandpassed signal
        quad = np.fft.ifft2(F * bp * vortex)  # ~ b * sin(psi), isotropic quadrature companion
        z = band.real + 1j * quad.real
        band_psi[k] = np.angle(z)
        band_amp[k] = np.abs(z)

    ys, xs = np.mgrid[0:h, 0:w]
    psi = band_psi[band_idx, ys, xs]
    amp = band_amp[band_idx, ys, xs]

    ref = float(np.median(amp[mask])) if mask.any() else float(np.median(amp) + 1e-6)
    pc = np.tanh(amp / (ref + 1e-6)).astype(np.float32)
    psi = np.where(mask, psi, 0.0).astype(np.float32)
    pc = np.where(mask, pc, 0.0).astype(np.float32)
    return psi, pc
