"""Fidelity to real spoofs (Supplementary Sections S-IX and S-XI; Table tab:fid28): KID, FID and precision, recall,
density, coverage.

- Features: torch-fidelity Inception-v3 (`inception-v3-compat`, 2048-d pool features) of 8-bit grayscale images resized
  to 512 x 512 and replicated to three channels. FID, KID and PRDC all use these Inception features. (VGG16 fc2 features,
  `vgg16_fc2_features`, are used only for the authenticity score of `spoofgen.copying`.)
- KID x 10^3: unbiased polynomial-kernel MMD^2, k(x, y) = (x.y / d + 1)^3, averaged over 100 subsets of min(100, n)
  images drawn with seed 20261016 (real subsets first, then generated subsets); the standard deviation over the subsets
  (ddof 1) is also returned.
- FID: Frechet distance of the Gaussian fits (pytorch-fid `calculate_frechet_distance`).
- PRDC: official `prdc.compute_prdc` (Naeem et al., 2020) with k = 5 on equal-size sets (the larger set is subsampled
  20 times with a fixed seed when sizes differ, and the results are averaged).
"""
from __future__ import annotations

import numpy as np

SEED = 20261016


def set_to_uint8(x) -> np.ndarray:
    """One image of a rendered set (float in [-1, 1], bright ridges) -> the 8-bit image (dark ridges) that the paper's
    fidelity measurements read: round(clip((1 - x) * 127.5, 0, 255))."""
    return np.clip((1 - np.asarray(x, np.float32)) * 127.5, 0, 255).round().astype(np.uint8)


def export_set_pngs(npy_path: str, out_dir: str) -> list[str]:
    """Write every image of a rendered set as <out_dir>/<index:04d>.png, in set order; return the paths."""
    import os
    from PIL import Image
    a = np.load(npy_path, mmap_mode="r"); os.makedirs(out_dir, exist_ok=True); paths = []
    for i in range(len(a)):
        p = f"{out_dir}/{i:04d}.png"
        Image.fromarray(set_to_uint8(a[i])).save(p); paths.append(p)
    return paths


def inception_features(paths, batch_size: int = 32, device: str = "cpu", weights_path=None) -> np.ndarray:
    import torch
    from PIL import Image
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    kw = {"name": "inception-v3-compat", "features_list": ["2048"]}
    if weights_path is not None:
        kw["feature_extractor_weights_path"] = str(weights_path)
    ext = FeatureExtractorInceptionV3(**kw).to(device).eval()
    feats = []
    for s in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[s:s + batch_size]:
            with Image.open(p) as im:
                g = np.asarray(im.convert("L").resize((512, 512), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
            imgs.append(np.repeat(g[None], 3, axis=0))
        with torch.no_grad():
            out = ext(torch.from_numpy(np.stack(imgs)).to(device))
        out = out[0] if isinstance(out, (tuple, list)) else out
        feats.append(out.detach().cpu().numpy().reshape(len(imgs), -1))
    return np.concatenate(feats).astype(np.float64)


def vgg16_fc2_features(paths, batch_size: int = 32, device: str = "cpu") -> np.ndarray:
    import torch
    import torchvision
    from PIL import Image
    m = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).eval().to(device)
    tf = torchvision.transforms.Compose([torchvision.transforms.Resize((224, 224)), torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for s in range(0, len(paths), batch_size):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + batch_size]]).to(device)
        with torch.no_grad():
            out.append(m.classifier[:5](torch.flatten(m.avgpool(m.features(x)), 1)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def _poly(a, b, d):
    return (a @ b.T / float(d) + 1.0) ** 3


def _mmd2(r, g, d):
    n, m = len(r), len(g)
    krr, kgg, krg = _poly(r, r, d), _poly(g, g, d), _poly(r, g, d)
    return float((krr.sum() - np.trace(krr)) / (n * (n - 1)) + (kgg.sum() - np.trace(kgg)) / (m * (m - 1)) - 2.0 * krg.mean())


def kid(real, generated, subsets: int = 100, subset_size: int | None = None, seed: int = SEED) -> dict:
    """KID x 10^3 (mean and standard deviation over subsets)."""
    r, g = np.asarray(real, np.float64), np.asarray(generated, np.float64)
    size = subset_size or min(100, len(r), len(g))
    rng = np.random.default_rng(seed)
    ri = [rng.choice(len(r), size, replace=False) for _ in range(subsets)]
    gi = [rng.choice(len(g), size, replace=False) for _ in range(subsets)]
    vals = [_mmd2(r[list(a)], g[list(b)], r.shape[1]) for a, b in zip(ri, gi)]
    return {"kid_x1000": float(np.mean(vals) * 1000.0), "subset_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "subsets": subsets, "subset_size": int(size)}


def fid(real, generated) -> float:
    from pytorch_fid.fid_score import calculate_frechet_distance
    a, b = np.asarray(real, np.float64), np.asarray(generated, np.float64)
    return float(calculate_frechet_distance(b.mean(0), np.cov(b, rowvar=False), a.mean(0), np.cov(a, rowvar=False)))


def prdc(real, generated, k: int = 5, repeats: int = 20, seed: int = SEED) -> dict:
    import contextlib
    import io
    from prdc import compute_prdc
    R, G = np.asarray(real, np.float32), np.asarray(generated, np.float32)
    n = min(len(R), len(G))
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(1 if len(R) == len(G) else repeats):
        r = R if len(R) == n else R[rng.choice(len(R), n, replace=False)]
        g = G if len(G) == n else G[rng.choice(len(G), n, replace=False)]
        with contextlib.redirect_stdout(io.StringIO()):
            res.append({a: float(b) for a, b in compute_prdc(r, g, nearest_k=k).items()})
    return {a: float(np.mean([x[a] for x in res])) for a in ("precision", "recall", "density", "coverage")}
