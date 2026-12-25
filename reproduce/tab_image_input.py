"""Table S-tab:image_input: our generator versus the image-input variant on 200 FVC2004 fingers (DB1_A and DB2_A, first
impression), a dataset not used to train either generator; means over three generator seeds.

TMR: FLARE TMR at FMR 0.1 % of the spoof rendered from impression 1 against impression 2 of the same finger, with the
threshold from the impostor pairs of the same score matrix (as in Table S-tab:source_identity). FID: against the real
LivDet2015 training spoofs of the target material (`spoofgen.fidelity.fid`; 200 samples per arm).
Inputs: --layout JSON mapping "<arm>|<code>" to the FLARE score matrix (npz with mat, qn, gn) (arms ours_g1..3, image_g1..3); --fid JSON {"<arm>|<code>": fid}.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import identity as ID  # noqa: E402

CODES = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]


def tmr(path, fmr=0.001):
    z = np.load(path); gen, imp = ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist())
    t = ID.threshold_at_fmr(imp, fmr); return 100 * float(np.mean([v >= t for v in gen.values()]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True); ap.add_argument("--fid"); ap.add_argument("--arms", default="ours,image")
    ap.add_argument("--out", default="results/tab_image_input.json")
    a = ap.parse_args(); lay = json.load(open(a.layout)); fid = json.load(open(a.fid)) if a.fid else {}
    out = {}
    for c in CODES:
        r = {}
        for arm in a.arms.split(","):
            keys = [f"{arm}_g{k}|{c}" for k in (1, 2, 3)]
            missing = [k for k in keys if k not in lay]
            if missing:
                raise SystemExit(f"missing score matrices: {missing}")
            per = [tmr(lay[k]) for k in keys]
            r[f"tmr_{arm}"] = {"mean": float(np.mean(per)), "per_seed": per}
            if fid:
                r[f"fid_{arm}"] = float(np.mean([fid[k] for k in keys]))
        out[c] = r
        print(c, {k: (round(v["mean"], 1) if isinstance(v, dict) else round(v, 1)) for k, v in r.items()}, {k: [round(x, 1) for x in v["per_seed"]] for k, v in r.items() if isinstance(v, dict)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
