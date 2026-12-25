"""Identities built from a model, without a person's fingerprint image (Section III-E; Supplementary "Reproducibility
Details for the Finger Sources").

Identity k = 0..199 uses NumPy default_rng(10000 + k) for its geometry and default_rng(30000 + k) for its noise.
- Finger class drawn with frequencies 0.037 (arch), 0.029 (tented arch), 0.338 (left loop), 0.317 (right loop),
  0.279 (whorl).
- Finger region: superellipse with exponent 2.6 in the 512 x 512 frame; area drawn from the finger-region areas of 200
  LivDet2015 training live images (100 GreenBit, 100 CrossMatch), height-to-width ratio N(1.35, 0.1) clipped to
  [1.1, 1.6], centre offset N(0, 8 px) horizontally and N(0, 15 px) vertically.
- Orientation field: zero-pole model (Sherlock and Monro, 1993) with class-dependent core and delta positions perturbed
  by noise and a global rotation N(0, 8 deg).
- Base ridge period drawn from the ridge periods measured on the same 200 live images, varying smoothly by +-8 %
  (Gaussian smoothing sigma = 40 px).
- Ridge pattern grown by 15 iterations of Gabor filtering with 12 orientations and three period scales
  (0.92, 1.00, 1.08) (Cappelli et al., 2000).
- Noise at the level of the ridge pattern, following components of the SFinGe noise model (Cappelli et al., 2004):
  dry and wet regions, local blur, region-wise contrast, dry patches and additive noise, with the parameters in
  NOISE, set by a coordinate search so that the median confidence and phase-amplitude statistics of the encoded
  identities match those of the 200 training live images (`fit_inputs`).
Each identity is then encoded by the extractor at 500 ppi with its finger region as support.

The empirical inputs (areas and periods of the 200 training live images) are licensed-data statistics and are not
distributed; `fit_inputs` recomputes them from LivDet2015.
"""
from __future__ import annotations

import numpy as np

CLASSES = {"arch": 0.037, "tented_arch": 0.029, "left_loop": 0.338, "right_loop": 0.317, "whorl": 0.279}
SHAPE = (512, 512)
NOISE = {"blur": 0.9, "contrast_floor": 1.0, "dry_patches": 25.0, "noise_sigma": 0.4, "dry_wet_threshold": 0.3, "blur_sigma": 1.6}


def draw_class(rng):
    k = list(CLASSES); p = np.array([CLASSES[x] for x in k]); return k[int(rng.choice(len(k), p=p / p.sum()))]


def _grid(sh):
    y, x = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float64); return x, y


def zero_pole_orientation(sh, cores, deltas, theta0=0.0):
    """theta = theta0 + 1/2 sum arg(z - core) - 1/2 sum arg(z - delta) (mod pi); points are (x, y)."""
    x, y = _grid(sh); th = np.full(sh, theta0, np.float64)
    for cx, cy in cores:
        th += 0.5 * np.arctan2(y - cy, x - cx)
    for dx, dy in deltas:
        th -= 0.5 * np.arctan2(y - dy, x - dx)
    return np.mod(th, np.pi)


def arch_orientation(sh, x0, y0, w, h, theta0=0.0):
    x, y = _grid(sh)
    return np.mod(theta0 - 0.7 * np.tanh((x - x0) / (0.25 * w)) * np.exp(-((y - y0) / (0.45 * h)) ** 2), np.pi)


def superellipse(sh, w, h, cy, cx=None, mu=2.6):
    x, y = _grid(sh); cx = sh[1] / 2 if cx is None else cx
    return (np.abs((x - cx) / (w / 2)) ** mu + np.abs((y - cy) / (h / 2)) ** mu) <= 1.0


def _area_factor(mu=2.6):
    """Area of a superellipse with exponent mu, in units of w h."""
    from math import gamma
    return gamma(1 + 1 / mu) ** 2 / gamma(1 + 2 / mu)


def _smooth_noise(rng, sh, sigma_px):
    F = np.fft.fft2(rng.standard_normal(sh)); u = np.fft.fftfreq(sh[1]); v = np.fft.fftfreq(sh[0])
    U, V = np.meshgrid(u, v); r = np.real(np.fft.ifft2(F * np.exp(-2 * (np.pi * sigma_px) ** 2 * (U ** 2 + V ** 2))))
    return r / (np.abs(r).max() + 1e-9)


def _gabor_spectrum(sh, theta, period, sigma_f):
    """Even Gabor filter in the frequency domain: two Gaussian lobes at +-f along the ridge normal (theta + pi/2)."""
    u = np.fft.fftfreq(sh[1]); v = np.fft.fftfreq(sh[0]); U, V = np.meshgrid(u, v)
    f = 1.0 / period; a = theta + np.pi / 2; u0, v0 = f * np.cos(a), f * np.sin(a)
    g = lambda p, q: np.exp(-((U - p) ** 2 + (V - q) ** 2) / (2 * sigma_f ** 2))  # noqa: E731
    return g(u0, v0) + g(-u0, -v0)


def grow_ridges(theta, pmap, rng, n_iter=15, n_orient=12, scales=(0.92, 1.0, 1.08)):
    """I <- sum_bin w_bin(x) (Gabor_bin * I), normalized and clipped to [-1, 1]; linear interpolation between the two
    nearest orientation bins and the two nearest period scales."""
    sh = theta.shape; P0 = float(np.median(pmap)); ps = [P0 * c for c in scales]
    angs = np.arange(n_orient) * np.pi / n_orient
    K = [[_gabor_spectrum(sh, a, p, sigma_f=0.18 / p) for p in ps] for a in angs]
    t = theta / (np.pi / n_orient); i0 = np.floor(t).astype(int) % n_orient; i1 = (i0 + 1) % n_orient; wa = t - np.floor(t)
    q = np.clip((pmap / P0 - scales[0]) / (scales[1] - scales[0]), 0, len(ps) - 1 - 1e-9); j0 = np.floor(q).astype(int); wb = q - j0
    I = _smooth_noise(rng, sh, 1.0)
    for _ in range(n_iter):
        F = np.fft.fft2(I); out = np.zeros(sh)
        for a in range(n_orient):
            sel_a = np.where(i0 == a, 1 - wa, 0.0) + np.where(i1 == a, wa, 0.0)
            if not sel_a.any():
                continue
            for j in range(len(ps)):
                sel_b = np.where(j0 == j, 1 - wb, 0.0) + np.where(j0 + 1 == j, wb, 0.0)
                wgt = sel_a * sel_b
                if wgt.any():
                    out += wgt * np.real(np.fft.ifft2(F * K[a][j]))
        I = np.clip(out / (out.std() + 1e-9) * 1.5, -1.0, 1.0)
    return I


def _blur(I, sigma):
    u = np.fft.fftfreq(I.shape[1]); v = np.fft.fftfreq(I.shape[0]); U, V = np.meshgrid(u, v)
    return np.real(np.fft.ifft2(np.fft.fft2(I) * np.exp(-2 * (np.pi * sigma) ** 2 * (U ** 2 + V ** 2))))


def _minmax3(I, f):
    P = np.pad(I, 1, mode="edge"); out = P[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out = f(out, P[1 + dy:P.shape[0] - 1 + dy, 1 + dx:P.shape[1] - 1 + dx])
    return out


def ridge_noise(x, m, rng, t=NOISE):
    """Noise at the level of the ridge pattern: dry/wet regions (3 x 3 erosion/dilation where a smooth field exceeds
    +-t["dry_wet_threshold"]), local blur (weight t["blur"], sigma t["blur_sigma"]), region-wise contrast with floor
    t["contrast_floor"], t["dry_patches"] dry patches per 10^4 px of finger region, additive Gaussian noise with sigma
    t["noise_sigma"]."""
    sh = x.shape; m = np.asarray(m, bool); I = np.where(m, 2 * np.asarray(x, np.float64) - 1, 0.0)
    F1, F2, F3 = (_smooth_noise(rng, sh, s) for s in (40.0, 40.0, 25.0))
    k = t["dry_wet_threshold"]
    I = np.where(F3 > k, _minmax3(I, np.minimum), np.where(F3 < -k, _minmax3(I, np.maximum), I))
    w = np.clip(t["blur"] * (1 + F1), 0, 1); I = (1 - w) * I + w * _blur(I, t["blur_sigma"])
    I = I * np.clip(t["contrast_floor"] + (1 - t["contrast_floor"]) * (0.5 + 0.5 * F2), 0, 1)
    ys, xs = np.where(m); n = int(t["dry_patches"] * m.sum() / 1e4)
    if n:
        yy, xx = np.mgrid[0:sh[0], 0:sh[1]]
        for i in rng.choice(len(ys), n, replace=False):
            r = rng.uniform(2, 5); y0, x0 = ys[i], xs[i]; sl = (slice(max(0, y0 - 6), y0 + 7), slice(max(0, x0 - 6), x0 + 7))
            d = (yy[sl] - y0) ** 2 + (xx[sl] - x0) ** 2 <= r * r; I[sl][d] = -np.abs(I[sl][d]).mean() if d.any() else 0
    I = I + rng.normal(0, t["noise_sigma"], sh)
    return (np.clip(0.5 + 0.5 * I, 0, 1) * m).astype(np.float32)


def build_identity(k: int, shapes: list, periods: list, areas: list, noise: dict | None = NOISE,
                   n_iter: int = 15, n_orient: int = 12, period_var: float = 0.08) -> dict:
    """Ridge pattern x in [0, 1] (ridges high, 0 outside the finger region) and finger region of identity k.

    shapes: (w, h, cy) of the 200 live images (only their order is used to draw from the generator stream);
    periods: ridge periods (px) of the live images; areas: finger-region areas as fractions of the frame."""
    rng = np.random.default_rng(10_000 + int(k))
    cls = draw_class(rng)
    w, h, cy = shapes[int(rng.integers(len(shapes)))]; P0 = float(periods[int(rng.integers(len(periods)))])
    cx = SHAPE[1] / 2 + rng.normal(0, 8)
    a = float(areas[int(rng.integers(len(areas)))]) * SHAPE[0] * SHAPE[1]; r = float(np.clip(rng.normal(1.35, 0.1), 1.1, 1.6))
    w = float(np.sqrt(a / (r * _area_factor()))); h = r * w; cy = SHAPE[0] / 2 + rng.normal(0, 15)
    m = superellipse(SHAPE, w, h, cy, cx)
    j = lambda s: rng.normal(0, s)  # noqa: E731
    rot = j(np.deg2rad(8))
    if cls == "arch":
        th = arch_orientation(SHAPE, cx + j(0.05 * w), cy + j(0.05 * h), w, h, rot); cores, deltas = [], []
    else:
        if cls == "tented_arch":
            cores = [(cx + j(0.03 * w), cy - 0.02 * h + j(0.04 * h))]; deltas = [(cores[0][0] + j(0.02 * w), cores[0][1] + 0.16 * h + j(0.03 * h))]
        elif cls in ("left_loop", "right_loop"):
            s = 1 if cls == "left_loop" else -1
            cores = [(cx - s * 0.05 * w + j(0.04 * w), cy - 0.06 * h + j(0.05 * h))]
            deltas = [(cx + s * 0.30 * w + j(0.04 * w), cy + 0.22 * h + j(0.04 * h))]
        else:  # whorl
            c0 = (cx + j(0.04 * w), cy - 0.08 * h + j(0.04 * h)); cores = [c0, (c0[0] + j(0.03 * w), c0[1] + 0.10 * h + j(0.02 * h))]
            deltas = [(cx - 0.32 * w + j(0.04 * w), cy + 0.24 * h + j(0.04 * h)), (cx + 0.32 * w + j(0.04 * w), cy + 0.24 * h + j(0.04 * h))]
        th = zero_pole_orientation(SHAPE, cores, deltas, theta0=rot)
    pmap = P0 * (1 + period_var * _smooth_noise(rng, SHAPE, 40.0))
    I = grow_ridges(th, pmap, rng, n_iter=n_iter, n_orient=n_orient)
    x = ((0.5 + 0.5 * I) * m).astype(np.float32)
    if noise:
        x = ridge_noise(x, m, np.random.default_rng(30_000 + int(k)), noise)
    return {"x": x, "mask": m, "class": cls, "P0": P0, "cores": cores, "deltas": deltas}


def encode_identity(ident: dict) -> np.ndarray:
    """B (4 channels, float16 values) of a model-built identity, its finger region as support."""
    from .extractor import extract_b
    return extract_b(ident["x"], ident["mask"]).astype(np.float16)


# ---------------------------------------------------------------- empirical inputs from LivDet2015 training live images
def ridge_period(x, m, block: int = 32):
    """Median ridge period (px) of an image: autocorrelation along the ridge normal in 32 x 32 blocks fully inside the
    finger region with coherence >= 0.5, first peak beyond lag 3 with parabolic refinement; None with < 5 blocks."""
    import cv2
    x = x.astype(np.float32); gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    han = np.outer(np.hanning(block), np.hanning(block)).astype(np.float32); P = []
    t = np.arange(1, 26, dtype=np.float32)
    for i in range(0, x.shape[0] - block + 1, block):
        for j in range(0, x.shape[1] - block + 1, block):
            if m[i:i + block, j:j + block].mean() < 0.9:
                continue
            bx, by = gx[i:i + block, j:j + block], gy[i:i + block, j:j + block]
            gxx, gyy, gxy = (bx * bx).sum(), (by * by).sum(), (bx * by).sum()
            coh = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2) / (gxx + gyy + 1e-9)
            if coh < 0.5:
                continue
            th = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
            b = (x[i:i + block, j:j + block] - x[i:i + block, j:j + block].mean()) * han
            F = np.fft.fft2(b, s=(2 * block, 2 * block)); ac = np.fft.fftshift(np.real(np.fft.ifft2(F * np.conj(F))))
            ac = ac / (ac[block, block] + 1e-9)
            xs = (block + t * np.cos(th)).astype(np.float32); ys = (block + t * np.sin(th)).astype(np.float32)
            pr = cv2.remap(ac.astype(np.float32), xs[None], ys[None], cv2.INTER_LINEAR)[0]
            for k in range(3, len(t) - 1):
                if pr[k] > pr[k - 1] and pr[k] >= pr[k + 1] and pr[k] > 0.05:
                    a0, a1, a2 = pr[k - 1], pr[k], pr[k + 1]; dd = a0 - 2 * a1 + a2
                    P.append(float(t[k] + (0.5 * (a0 - a2) / dd if dd < 0 else 0.0))); break
    return float(np.median(P)) if len(P) >= 5 else None


def fit_inputs(livdet2015_root: str, seed: int = 20261216) -> dict:
    """Shapes, ridge periods and finger-region areas of 200 training live images (100 GreenBit and 100 CrossMatch,
    drawn without replacement with `seed`), and the median confidence and phase-amplitude statistics (mean B_conf, mean
    and 10th percentile of p_c over the support) that the noise parameters were set to match."""
    import glob
    import cv2
    from . import extractor as E
    rng = np.random.default_rng(seed)
    paths = []
    for sen in ("GreenBit", "CrossMatch"):
        fs = sorted(glob.glob(f"{livdet2015_root}/Training/{sen}/Live/*"))
        paths += [fs[i] for i in sorted(rng.choice(len(fs), 100, replace=False))]
    shapes, periods, areas, conf, pc, pc10 = [], [], [], [], [], []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        B, prep = E.encode_image(im, 500.0)
        B = B.astype(np.float16).astype(np.float32)
        mm = prep.support.astype(bool); ys, xs = np.where(mm)
        shapes.append((int(xs.max() - xs.min()), int(ys.max() - ys.min()), float(ys.mean())))
        areas.append(float(mm.mean()))
        per = ridge_period(np.asarray(prep.x_hat, np.float32), mm)
        if per is not None and np.isfinite(per):
            periods.append(per)
        amp = np.hypot(B[2], B[3])
        conf.append(float(B[1][mm].mean())); pc.append(float(amp[mm].mean())); pc10.append(float(np.percentile(amp[mm], 10)))
    return {"shapes": shapes, "periods": periods, "areas": areas,
            "targets": {"conf": float(np.median(conf)), "pc": float(np.median(pc)), "pc_p10": float(np.median(pc10))}}
