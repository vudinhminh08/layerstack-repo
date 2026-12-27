"""Pair scores of BOZORTH3 and SourceAFIS for scripts/representation_input.py (Supplementary Section S-IV).

  NBIS_BIN=<nbis/bin> python scripts/matcher_scores.py --set FVC2000_DB1_A --fvc-root <FVC> \
      --jar tools/sourceafis/target/sourceafis-runner-1.0.jar --work tmp/matchers --scores scores/reader
  ... --set SD302_test --manifest <rows JSON>      (also N2N_plain)

FVC subsets: the 800 images of <FVC>/<edition>/Dbs/<db> in sorted file-name order, pairs of `matchers.fvc_pairs`.
SD302_test and N2N_plain: rows JSON = list of {"id", "path", "ppi", "subject", "frgp"} (+ "side" for N2N) in the order of
the set (part of the split lists available on request); pairs of `matchers.set_pairs`. Each image is resampled to
500 ppi (PNG for SourceAFIS, MINDTCT minutiae for BOZORTH3) under --work. Writes
<scores>/<set>__bozorth3__seed0.npz and <set>__sourceafis__seed0.npz with "gen" and "imp" in pair order.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import matchers as MT  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=[*MT.FVC_SETS, "SD302_test", "N2N_plain"])
    ap.add_argument("--fvc-root"); ap.add_argument("--manifest"); ap.add_argument("--jar", required=True)
    ap.add_argument("--work", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rows = MT.fvc_rows(a.fvc_root, a.set) if a.set in MT.FVC_SETS else json.load(open(a.manifest))
    gen, imp = MT.set_pairs(a.set, rows)
    work = os.path.abspath(f"{a.work}/{a.set}"); pngs, xyts = MT.prepare(rows, work, a.workers)
    sa = MT.sourceafis_scores(a.jar, pngs, gen + imp, a.workers)
    used = sorted({k for p in gen + imp for k in p}); pos = {k: n for n, k in enumerate(used)}
    S = MT.bozorth_matrix(xyts, used, used, work)
    bz = np.array([S[pos[i], pos[j]] for i, j in gen + imp], np.float32)
    os.makedirs(a.scores, exist_ok=True)
    for name, sc in (("sourceafis", sa), ("bozorth3", bz)):
        np.savez(f"{a.scores}/{a.set}__{name}__seed0.npz", gen=sc[:len(gen)], imp=sc[len(gen):])
        print(a.set, name, len(gen), "genuine", len(imp), "impostor")
