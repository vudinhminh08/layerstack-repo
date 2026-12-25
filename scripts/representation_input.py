"""Assemble the input of reproduce/tab_representation_identity.py from verification scores (Supplementary Section S-IV).

  python scripts/representation_input.py --scores <dir> --out results/representation_input.json

<dir>/<set>__<system>__seed<s>.npz holds the genuine and impostor scores of one system on one set ("gen", "imp"):
  sets     FVC2000_DB1_A, FVC2000_DB2_A, FVC2000_DB3_A, FVC2002_DB1_A, FVC2002_DB2_A, FVC2004_DB2_A, FVC2004_DB3_A
           (pairs of `fvc_pairs`), SD302_test, N2N_plain
  systems  B and raw_image (the reader of `spoofgen.reader` on B / on the raw image; seeds 0, 1, 2; scores of
           `reader.evaluate`'s masked cosine), bozorth3 and sourceafis (seed 0 only; BOZORTH3 of NBIS 5.0.0 on MINDTCT
           minutiae, SourceAFIS 3.18.1 with default parameters, both on the original images resampled to 500 ppi).
Thresholds: k = floor(FMR n_imp), the threshold just above the k-th largest impostor score of the same set
(`reader.threshold_at_fmr`). A reader row is the mean over its seeds; the FVC entry is the mean over the seven subsets.
Paired difference B - raw image on FVC: per genuine pair, the acceptance averaged over the three seeds; mean over the
subsets of the per-subset mean difference, with a 95 % interval from 4,000 resamples of fingers within each subset,
independently across subsets (NumPy default_rng(1729)).
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.reader import threshold_at_fmr  # noqa: E402

FVC = ["FVC2000_DB1_A", "FVC2000_DB2_A", "FVC2000_DB3_A", "FVC2002_DB1_A", "FVC2002_DB2_A", "FVC2004_DB2_A", "FVC2004_DB3_A"]
PROTOCOLS = {"fvc": (FVC, ("0.01", "0.001")), "sd302": (["SD302_test"], ("0.001", "0.0001")),
             "n2n": (["N2N_plain"], ("0.001", "0.0001"))}
SYSTEMS = {"B": (0, 1, 2), "raw_image": (0, 1, 2), "bozorth3": (0,), "sourceafis": (0,)}
REPS, SEED = 4000, 1729


def fvc_pairs(n_fingers: int = 100, n_imp: int = 8):
    """Pairs of one FVC subset. Images are indexed in the sorted order of their file names <finger>_<impression>.tif
    (so finger 100 precedes finger 10). Genuine pairs: all pairs of the impressions of each finger, fingers in the
    order of their first image (2,800); impostor pairs: all pairs of the first impressions, fingers in numeric order
    (4,950). Returns the genuine pairs, the impostor pairs and the finger (as a string) of each genuine pair."""
    names = sorted(f"{f}_{i}.tif" for f in range(1, n_fingers + 1) for i in range(1, n_imp + 1))
    by = {}
    for k, n in enumerate(names):
        f, i = (int(x) for x in n[:-4].split("_")); by.setdefault(f, {})[i] = k
    gen = [(imps[a], imps[b]) for imps in by.values() for a, b in itertools.combinations(sorted(imps), 2)]
    imp = list(itertools.combinations([by[f][1] for f in sorted(by)], 2))
    owner = np.array([str(f) for f, imps in by.items() for _ in itertools.combinations(sorted(imps), 2)])
    return gen, imp, owner


def acceptance(scores_dir, s, system, fmr):
    acc = []
    for seed in SYSTEMS[system]:
        z = np.load(f"{scores_dir}/{s}__{system}__seed{seed}.npz")
        acc.append((z["gen"] >= threshold_at_fmr(z["imp"], float(fmr))).astype(float))
    return np.mean(acc, 0)


def pooled_paired(parts, reps=REPS, seed=SEED):
    rng = np.random.default_rng(seed); est = np.zeros(reps)
    for values, owners in parts:
        u, inv = np.unique(owners, return_inverse=True)
        sm = np.bincount(inv, weights=values, minlength=len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
        pick = rng.integers(len(u), size=(reps, len(u))); est += sm[pick].sum(1) / c[pick].sum(1)
    est /= len(parts)
    return float(np.mean([v.mean() for v, _ in parts])), float(np.quantile(est, .025)), float(np.quantile(est, .975))


def assemble(scores_dir: str) -> dict:
    out = {}
    for system in SYSTEMS:
        out[system] = {p: {f: float(np.mean([acceptance(scores_dir, s, system, f).mean() for s in sets])) for f in fmrs}
                       for p, (sets, fmrs) in PROTOCOLS.items()}
    owner = fvc_pairs()[2]; out["paired_b_minus_raw"] = {}
    for f in PROTOCOLS["fvc"][1]:
        parts = []
        for s in FVC:
            d = acceptance(scores_dir, s, "B", f) - acceptance(scores_dir, s, "raw_image", f)
            if len(d) != len(owner):
                raise ValueError(f"{s}: {len(d)} genuine pairs, expected {len(owner)}")
            parts.append((d, owner))
        pt, lo, hi = pooled_paired(parts)
        out["paired_b_minus_raw"][f] = {"diff": pt, "lo": lo, "hi": hi}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = assemble(a.scores)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r["paired_b_minus_raw"]))
