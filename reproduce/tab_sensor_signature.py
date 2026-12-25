"""Table S-tab:sensor_signature: separation of the source sensor (FVC2004 DB1_A vs DB2_A) in generated spoofs.

Input: scores.npz with arrays "<arm>|<code>" of shape (3 classifier seeds, 200 sources) written by the cross-fitted
classifier of `spoofgen.sensor_classifier`; arms ours_g1..3, imask_g1..3, image_g1..3. Reported per code: median AUC over
generator seeds x classifier seeds for each input; D = L(image + mask) - L(ours) with L = |median AUC - 0.5|, and a 95 %
interval from 2,000 resamples (seed 7) of fingers within each dataset and of the three generator seeds.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import sensor_classifier as SC  # noqa: E402

CODES = ["cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue"]
KINDS = {"ours": ["ours_g1", "ours_g2", "ours_g3"], "imask": ["imask_g1", "imask_g2", "imask_g3"],
         "image": ["image_g1", "image_g2", "image_g3"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True); ap.add_argument("--names", default="", help="optional JSON {arm: key prefix}")
    ap.add_argument("--out", default="results/tab_sensor_signature.json")
    a = ap.parse_args()
    Z = np.load(a.scores); names = json.load(open(a.names)) if a.names else {}
    S = lambda arm, code: Z[f"{names.get(arm, arm)}|{code}"]  # noqa: E731
    y200 = np.array(SC.labels(range(200)))

    def L(kind, code, idx, gs):
        v = [SC.auc(S(KINDS[kind][g], code)[s][idx], y200[idx]) for g in gs for s in range(SC.N_SEEDS)]
        return abs(float(np.median(v)) - 0.5), float(np.median(v))
    rng = np.random.default_rng(7); full = np.arange(200); out = {}
    for code in CODES:
        pt = {k: L(k, code, full, [0, 1, 2]) for k in KINDS}
        bs = {"imask": [], "image": []}
        for _ in range(2000):
            idx = SC.bootstrap_fingers(rng); gs = list(rng.integers(0, 3, 3)); lc = L("ours", code, idx, gs)[0]
            bs["imask"].append(L("imask", code, idx, gs)[0] - lc); bs["image"].append(L("image", code, idx, gs)[0] - lc)
        out[code] = {"auc": {k: pt[k][1] for k in KINDS},
                     **{f"D_{k}": {"diff": pt[k][0] - pt["ours"][0], "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
                        for k, v in bs.items()}}
        d = out[code]["D_imask"]
        print(f"{code:14s} ours {pt['ours'][1]:.2f} imask {pt['imask'][1]:.2f} image {pt['image'][1]:.2f} D {d['diff']:+.3f} [{d['lo']:+.3f}; {d['hi']:+.3f}]")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
