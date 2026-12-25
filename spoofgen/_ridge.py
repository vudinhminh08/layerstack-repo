"""Ridge-flow primitives of the extractor: support mask, orientation and coherence, local ridge frequency.

All sizes derive from the physical ridge period (0.40-0.65 mm) and the image resolution (Table S-tab:extractor).
"""
import cv2
import numpy as np

RIDGE_PERIOD_MM = (0.40, 0.65)


def px_per_mm(ppi):
    return ppi / 25.4


def ridge_period_px(ppi):
    lo, hi = RIDGE_PERIOD_MM
    return lo * px_per_mm(ppi), hi * px_per_mm(ppi)


def normalize(img, target_mean=128.0, target_std=48.0):
    img = img.astype(np.float32)
    m, s = img.mean(), img.std() + 1e-6
    return np.clip((img - m) / s * target_std + target_mean, 0, 255)


def segment(img, ppi, thresh_scale=0.35):
    """Foreground mask from local variance, at ridge scale."""
    blk = max(8, int(round(ridge_period_px(ppi)[1])))
    f = img.astype(np.float32)
    mu = cv2.blur(f, (blk, blk))
    var = cv2.blur(f * f, (blk, blk)) - mu * mu
    std = np.sqrt(np.maximum(var, 0))
    thr = thresh_scale * std[std > 0].mean() if (std > 0).any() else 1.0
    m = (std > thr).astype(np.uint8)
    k = np.ones((blk, blk), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m.astype(bool)


def orientation_field(img, ppi, block=None, smooth=None):
    """Ridge orientation and coherence from the Sobel gradient structure tensor, averaged in the double-angle domain.

    Returns theta in [0, pi) - the ridge direction, NOT the gradient direction.
    """
    p_lo, p_hi = ridge_period_px(ppi)
    block = block or max(8, int(round(p_hi)))
    smooth = smooth or block * 2
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    # double-angle representation makes orientation averaging well defined
    gxx, gyy, gxy = gx * gx, gy * gy, gx * gy
    num = cv2.blur(2 * gxy, (block, block))
    den = cv2.blur(gxx - gyy, (block, block))
    num = cv2.GaussianBlur(num, (0, 0), smooth / 3.0)
    den = cv2.GaussianBlur(den, (0, 0), smooth / 3.0)
    theta = 0.5 * np.arctan2(num, den) + np.pi / 2.0     # +90deg: gradient -> ridge
    coh_num = np.sqrt(num ** 2 + den ** 2)
    coh_den = cv2.blur(gxx + gyy, (block, block)) + 1e-6
    coherence = np.clip(coh_num / coh_den, 0, 1)
    return np.mod(theta, np.pi).astype(np.float32), coherence.astype(np.float32)


def ridge_frequency(img, theta, ppi, block=None):
    """Local ridge frequency (cycles/px): autocorrelation of the projection across the ridges in 2P x 2P patches
    (P = longest admissible period), sub-pixel peak, Gaussian smoothing with sigma = 2P/3."""
    p_lo, p_hi = ridge_period_px(ppi)
    half = int(block) // 2 if block else int(round(p_hi))
    W = 2 * half
    h, w = img.shape
    f = normalize(img)
    freq = np.zeros((h, w), np.float32)
    step = max(4, half)
    for y in range(half, h - half, step):
        for x in range(half, w - half, step):
            th = theta[y, x]
            patch = f[y - half:y + half, x - half:x + half]
            # rotate so ridges run horizontally -> intensity varies along rows
            M = cv2.getRotationMatrix2D((half, half), float(np.degrees(th)), 1.0)
            rot = cv2.warpAffine(patch, M, (W, W), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
            c = W // 4
            proj = rot[c:W - c, c:W - c].mean(axis=1)
            proj = proj - proj.mean()
            if proj.std() < 1e-3:
                continue
            n = len(proj)
            ac = np.correlate(proj, proj, 'full')[n - 1:] / (n - np.arange(n))
            lo, hi = int(np.floor(p_lo)), min(int(np.ceil(p_hi)) + 1, n - 2)
            if hi <= lo + 1:
                continue
            k = lo + int(np.argmax(ac[lo:hi + 1]))
            a, b, cc = ac[k - 1], ac[k], ac[k + 1]
            den = a - 2.0 * b + cc
            lag = k + (0.5 * (a - cc) / den if abs(den) > 1e-9 else 0.0)
            freq[y - half:y + half, x - half:x + half] = 1.0 / float(np.clip(lag, p_lo, p_hi))
    if (freq > 0).any():
        freq = cv2.GaussianBlur(freq, (0, 0), W / 3.0)
        med = np.median(freq[freq > 0])
        freq[freq <= 0] = med
    else:
        freq[:] = 1.0 / ((p_lo + p_hi) / 2)
    return freq
