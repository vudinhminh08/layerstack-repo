"""Source-capture copying (Section IV-D; Supplementary Sections S-VII and S-XV "Copying criterion").

- Memorization criterion of Gu et al. (TMLR 2025), following Yoon et al. (2023), as in the official
  sail-sg/DiffMemorize `mem_ratio.py`: L2 distance between 8-bit pixel values of the 512 x 512 single-channel images,
  divided by sqrt(H W C); a generated image is a copy when d1 / d2 < 1/3, d1 and d2 being its distances to the nearest
  and second-nearest reference image. The reference set is the source live images of the generator. (The official
  code replicates grayscale images to three channels; the distance divided by sqrt(3 H W) equals the one-channel
  distance divided by sqrt(H W).) Computed in float64.
- Authenticity of Alaa et al. (ICML 2022) on VGG16 fc2 features, with the source live training images as the real set:
  `compute_alpha_precision` reproduced from vanderschaarlab/evaluating-generative-models (metrics/evaluation.py,
  MIT License, see THIRD_PARTY_NOTICES.md), of which only the authenticity output is used.
"""
from __future__ import annotations

import numpy as np


def to_uint8(a) -> np.ndarray:
    """Prepared image in [-1, 1] (bright ridges) -> 8-bit image with dark ridges."""
    return np.clip((1 - np.asarray(a, np.float32)) * 127.5, 0, 255).round().astype(np.uint8)


def memorization(generated, reference, chunk: int = 64) -> dict:
    """Per generated image: d1, d2, index of the nearest reference, and the copy decision d1 / d2 < 1/3."""
    import torch
    g = torch.from_numpy(np.asarray(generated).reshape(len(generated), -1).astype(np.float64))
    r = torch.from_numpy(np.asarray(reference).reshape(len(reference), -1).astype(np.float64))
    hw = g.shape[1]
    d1, d2, nn1 = [], [], []
    for s in range(0, len(g), chunk):
        d = torch.cdist(g[s:s + chunk], r) / np.sqrt(hw)
        v, i = torch.topk(d, k=2, dim=1, largest=False)
        d1.append(v[:, 0].numpy()); d2.append(v[:, 1].numpy()); nn1.append(i[:, 0].numpy())
    d1, d2, nn1 = np.concatenate(d1), np.concatenate(d2), np.concatenate(nn1)
    return {"d1": d1, "d2": d2, "nn1": nn1, "copy": (d1 / d2) < 1 / 3}


# --- reproduced from vanderschaarlab/evaluating-generative-models/metrics/evaluation.py (MIT License) ---
def compute_alpha_precision(real_data, synthetic_data, emb_center):
    import torch
    from sklearn.neighbors import NearestNeighbors
    device = 'cpu'
    emb_center = torch.tensor(emb_center, device=device)
    n_steps = 30
    alphas = np.linspace(0, 1, n_steps)
    Radii = np.quantile(torch.sqrt(torch.sum((torch.tensor(real_data).float() - emb_center) ** 2, dim=1)), alphas)
    synth_center = torch.tensor(np.mean(synthetic_data, axis=0)).float()
    alpha_precision_curve = []
    beta_coverage_curve = []
    synth_to_center = torch.sqrt(torch.sum((torch.tensor(synthetic_data).float() - emb_center) ** 2, dim=1))
    nbrs_real = NearestNeighbors(n_neighbors=2, n_jobs=-1, p=2).fit(real_data)
    real_to_real, _ = nbrs_real.kneighbors(real_data)
    nbrs_synth = NearestNeighbors(n_neighbors=1, n_jobs=-1, p=2).fit(synthetic_data)
    real_to_synth, real_to_synth_args = nbrs_synth.kneighbors(real_data)
    real_to_real = torch.from_numpy(real_to_real[:, 1].squeeze())
    real_to_synth = torch.from_numpy(real_to_synth.squeeze())
    real_to_synth_args = real_to_synth_args.squeeze()
    real_synth_closest = synthetic_data[real_to_synth_args]
    real_synth_closest_d = torch.sqrt(torch.sum((torch.tensor(real_synth_closest).float() - synth_center) ** 2, dim=1))
    closest_synth_Radii = np.quantile(real_synth_closest_d, alphas)
    for k in range(len(Radii)):
        precision_audit_mask = (synth_to_center <= Radii[k]).detach().float().numpy()
        alpha_precision = np.mean(precision_audit_mask)
        beta_coverage = np.mean(((real_to_synth <= real_to_real) * (real_synth_closest_d <= closest_synth_Radii[k])).detach().float().numpy())
        alpha_precision_curve.append(alpha_precision)
        beta_coverage_curve.append(beta_coverage)
    authen = real_to_real[real_to_synth_args] < real_to_synth
    authenticity = np.mean(authen.numpy())
    Delta_precision_alpha = 1 - 2 * np.sum(np.abs(np.array(alphas) - np.array(alpha_precision_curve))) * (alphas[1] - alphas[0])
    Delta_coverage_beta = 1 - 2 * np.sum(np.abs(np.array(alphas) - np.array(beta_coverage_curve))) * (alphas[1] - alphas[0])
    return alphas, alpha_precision_curve, beta_coverage_curve, Delta_precision_alpha, Delta_coverage_beta, authenticity
# --- end of reproduced code ---


def authenticity(real_features, synthetic_features) -> float:
    real = np.asarray(real_features, np.float64); synth = np.asarray(synthetic_features, np.float64)
    return float(compute_alpha_precision(real, synth, real.mean(0))[-1])
