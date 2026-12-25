"""Table S-tab:source_identity: FLARE TMR (%) of spoofs rendered (generator seed 1) from FVC2004 fingers of three sensors.

For each FVC2004 dataset (DB1_A, DB2_A optical; DB3_A thermal sweeping, encoded at its native 512 ppi), the spoof
rendered from impression i of each of the 100 fingers is matched against impression j of the same finger. As in the
runs behind the published numbers, the threshold at FMR 1 % / 0.1 % is set from the 9,900 different-finger pairs of the
same score matrix: for the live reference these are live-to-live impostor pairs, for a material code they are pairs of
a spoof and the live capture of another finger. The live reference matches impression i against impression j. Reported: (i, j) = (1, 2) at FMR 1 % / 0.1 %, and the mean over
the eight pairs (i, i mod 8 + 1), i = 1..8, at FMR 0.1 %.

Inputs: score matrices scores/<db>_<i>_<j>/<arm>/scores.npz (arm = live or a material code; numpy npz with mat, qn, gn).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import identity as ID  # noqa: E402

DBS = ["DB1_A", "DB2_A", "DB3_A"]
ARMS = ["live", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]


def tmr(path, fmr):
    z = np.load(path); gen, imp = ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist())
    t = ID.threshold_at_fmr(imp, fmr)
    return float(np.mean([v >= t for v in gen.values()]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="scores/fvc2004"); ap.add_argument("--out", default="results/tab_source_identity.json")
    a = ap.parse_args(); out = {}
    for arm in ARMS:
        out[arm] = {}
        for db in DBS:
            p = lambda i, j: f"{a.scores}/{db}_{i}_{j}/{arm}/scores.npz"  # noqa: E731
            out[arm][db] = {"1>2": {str(f): tmr(p(1, 2), f) for f in ID.FMRS},
                            "mean8_0.001": float(np.mean([tmr(p(i, i % 8 + 1), 0.001) for i in range(1, 9)]))}
        r = out[arm]
        print(f"{arm:14s} " + "  ".join(f"{db} {100 * r[db]['1>2']['0.01']:.0f}/{100 * r[db]['1>2']['0.001']:.0f} "
                                         f"mean8 {100 * r[db]['mean8_0.001']:.1f}" for db in DBS))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
