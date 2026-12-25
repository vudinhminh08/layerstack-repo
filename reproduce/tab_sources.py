"""Table tab:sources: TSTR AUC (%) on LivDet2015 for spoofs rendered from other finger sources by the frozen
generators (ours: B input; image + mask: the image-input generators on the masked image), with the floor of Table
S-tab:tstr_main_results. Each source finger is rendered once per material code and generator seed (FVC2004 DB1_A, DB2_A,
DB3_A: 100 fingers, 700 spoofs per seed; SFinGe and model-built identities: 200 fingers, 1,400 spoofs per seed); one
detector per generator seed is trained on all spoofs of that seed, with ten detector seeds (30 runs per arm).

Arms (layout keys prefixed "sources/"): ours_<src>_g1..3 for src in db1, db2, db3, sfinge, model; imask_<src>_g1..3 for
src in db1, db2, db3, sfinge; floor. Reported: median AUC per arm and combination, the mean over the 11 combinations,
and ours - image + mask per source with 95 % intervals (seed 3).
"""
import argparse

import numpy as np

from common import ALL11, Arms, dump, stats

SOURCES_OURS = ["db1", "db2", "db3", "sfinge", "model"]
SOURCES_IMASK = ["db1", "db2", "db3", "sfinge"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_sources.json")
    ap.add_argument("--intervals", action="store_true", help="also compute ours - image + mask with bootstrap intervals (slow)")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    arms = [f"ours_{s}" for s in SOURCES_OURS] + [f"imask_{s}" for s in SOURCES_IMASK]
    for c in ALL11:
        runs = {x: [r for g in (1, 2, 3) for r in A.runs_of(f"sources/{x}_g{g}", c, group=f"{x}_g{g}", expect=10)] for x in arms}
        fl = A.runs_of("sources/floor", c, group="floor", expect=10)
        row = {x: float(np.median([stats.auc(r.live, r.spoof) for r in v])) for x, v in runs.items()}
        row["floor"] = float(np.median([stats.auc(r.live, r.spoof) for r in fl]))
        if a.intervals:
            row["ours_minus_imask"] = {s: stats.bootstrap_diff(runs[f"ours_{s}"], runs[f"imask_{s}"], seed=3) for s in SOURCES_IMASK}
        out[c] = row
        print(f"{c:18s} " + " ".join(f"{x} {row[x]:5.1f}" for x in arms + ["floor"]))
    out["mean_of_11"] = {x: float(np.mean([out[c][x] for c in ALL11])) for x in arms + ["floor"]}
    print("mean", {k: round(v, 1) for k, v in out["mean_of_11"].items()})
    dump(out, a.out)
