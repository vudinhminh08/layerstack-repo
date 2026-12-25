"""Table S-tab:steps (and tab:steps in the appendix): FLARE TMR (%) at FMR 0.1 % of generated CrossMatch Play-Doh spoofs
on the training fingers, by generator checkpoint (2,500 to 30,000 steps), mean of the three generator seeds.

Protocol: each training finger's spoof (rendered from one capture) is matched against another live capture of the same
finger; the threshold at FMR 0.1 % is set from the impostor (different-finger) pairs of the same score matrix.
Inputs: scores/<seed>_<step>/scores.npz (numpy npz with mat, qn, gn), seed in g1, g2, g3 (layout JSON may map
"<seed>_<step>" to a path).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import identity as ID  # noqa: E402

STEPS = list(range(2500, 30001, 2500))
SEEDS = ["g1", "g2", "g3"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="scores/steps"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_steps.json")
    a = ap.parse_args(); lay = json.load(open(a.layout)) if a.layout else {}
    out = {"per_seed": {}, "mean": {}}
    for s in SEEDS:
        out["per_seed"][s] = {}
        for k in STEPS:
            z = np.load(lay.get(f"{s}_{k}", f"{a.scores}/{s}_{k}/scores.npz"))
            gen, imp = ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist()); t = ID.threshold_at_fmr(imp, 0.001)
            out["per_seed"][s][k] = 100 * float(np.mean([v >= t for v in gen.values()]))
    for k in STEPS:
        out["mean"][k] = float(np.mean([out["per_seed"][s][k] for s in SEEDS]))
    print("TMR @ 0.1 %:", {k / 1000: round(v, 1) for k, v in out["mean"].items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
