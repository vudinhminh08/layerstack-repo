"""Scores of the source-sensor classifier (Supplementary S-tab:sensor_signature), written as the scores.npz read by
reproduce/tab_sensor_signature.py.

  python scripts/sensor_scores.py --fvc-root <dir holding FVC2004/> --pad data/sources_pad --out results/sensor_scores.npz

Real images: the eight impressions of fingers 1-100 of FVC2004 DB1_A and DB2_A, prepared at 500 ppi (2 x_hat - 1) with
their supports. Generated sets: for every arm a in ours_g1..3, imask_g1..3, image_g1..3 and every training code c, the
spoofs rendered from the DB1_A and from the DB2_A sources (scripts/source_sets.py fvc, scripts/render_sets.py), stored in
<pad> as synth_<kind>_db1_g<k>_<c> and synth_<kind>_db2_g<k>_<c>; they are concatenated in source order (syn_000..099 =
DB1_A fingers 1-100, syn_100..199 = DB2_A fingers 1-100).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import extractor as E  # noqa: E402
from spoofgen import sensor_classifier as SC  # noqa: E402
from spoofgen.pad import data as P  # noqa: E402

CODES = ["cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue"]
ARMS = [f"{k}_g{g}" for k in ("ours", "imask", "image") for g in (1, 2, 3)]


def real_images(fvc_root: str):
    X = np.zeros((2, 100, 8, 512, 512), np.float16); M = np.zeros((2, 100, 8, 512, 512), bool)
    for d, db in enumerate(("DB1_A", "DB2_A")):
        for k in range(1, 101):
            for i in range(1, 9):
                p = f"{fvc_root}/FVC2004/Dbs/{db}/{k}_{i}.tif"
                im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if im is None:
                    sys.exit(f"cannot read {p}")
                prep = E.prepare(E.to_signal(im), 500.0)
                X[d, k - 1, i - 1] = (np.clip(prep.x_hat, 0, 1) * 2 - 1).astype(np.float16); M[d, k - 1, i - 1] = prep.support > 0.5
    return X, M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fvc-root", required=True); ap.add_argument("--pad", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    gen = {}
    for arm in ARMS:
        kind, g = arm.rsplit("_", 1)
        for c in CODES:
            parts = [np.asarray(P.load_set(a.pad, f"synth_{kind}_{src}_{g}_{c}")[0]) for src in ("db1", "db2")]
            if any(len(x) != 100 for x in parts):
                sys.exit(f"{arm} {c}: expected 100 + 100 spoofs, got {[len(x) for x in parts]}")
            gen[(arm, c)] = np.concatenate(parts)
    X, M = real_images(a.fvc_root)
    S = SC.cross_fitted_scores(X, M, gen, a.device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); SC.save_scores(S, a.out)
    print(f"{len(S)} score arrays -> {a.out}")
