"""Tables tab:livdet13 (main and supplementary) and S-tab:apcer13: TSTR on LivDet2013 CrossMatch with the frozen
generators (no retraining), on a subject-disjoint re-split (primary) and on the official split (reference).

Arms per split (detector seeds 1-10; ours: 3 generator seeds x 10): ours_g1..3, floor, abbas_retrained, ceiling (real
training spoofs of the split). Layout keys are "<split>/<arm>" with split in {resplit, official}; without a layout the
predictions are read from <runs>/<split>/<arm>/s*/predictions.csv. Spoof codes are cm13_<material>.
Reported: median AUC (ours with 95 % interval, seed 1), differences ours - floor and ours - baseline (seed 3); APCER at
BPCER 1 % and 5 % (oracle thresholds) on the re-split, with ours - baseline and ours - floor at BPCER 1 % (seed 5).
"""
import argparse

from common import Arms, dump, stats

MATS = ["cm13_bodydouble", "cm13_playdoh", "cm13_latex", "cm13_woodglue"]
OURS = ["ours_g1", "ours_g2", "ours_g3"]


def split_table(A: Arms, split: str, apcer: bool) -> dict:
    out = {}
    for d in MATS:
        g = lambda arm: A.runs_of(f"{split}/{arm}", d, group=arm)  # noqa: E731
        ours = [r for a in OURS for r in g(a)]
        fl, ab, ce = g("floor"), g("abbas_retrained"), g("ceiling")
        assert len(ours) == 30 and len(fl) == len(ab) == len(ce) == 10, (split, d)
        r = {"ours": stats.bootstrap_median(ours, seed=1), "abbas_retrained": stats.bootstrap_median(ab, seed=1),
             "floor": stats.bootstrap_median(fl, seed=1), "ceiling": stats.bootstrap_median(ce, seed=1),
             "ours_minus_floor": stats.bootstrap_diff(ours, fl, seed=3), "ours_minus_abbas": stats.bootstrap_diff(ours, ab, seed=3),
             "ours_minus_ceiling": stats.bootstrap_diff(ours, ce, seed=3)}
        if apcer:
            r["apcer"] = {}
            for b in (0.01, 0.05):
                v = {k: stats.median_apcer(x, b) for k, x in (("floor", fl), ("abbas_retrained", ab), ("ours", ours), ("ceiling", ce))}
                v["ours_minus_abbas"] = stats.bootstrap_diff_apcer(ours, ab, b, seed=5)
                v["ours_minus_floor"] = stats.bootstrap_diff_apcer(ours, fl, b, seed=5)
                r["apcer"][str(b)] = v
        out[d] = r
        print(f"{split:8s} {d:16s} floor {r['floor']['median']:5.1f} abbas {r['abbas_retrained']['median']:5.1f} ours "
              f"{r['ours']['median']:5.1f} [{r['ours']['lo']:.1f}; {r['ours']['hi']:.1f}] real {r['ceiling']['median']:5.1f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/livdet2013"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_livdet13.json")
    a = ap.parse_args()
    A = Arms(a.runs, a.layout)
    dump({"resplit": split_table(A, "resplit", apcer=True), "official": split_table(A, "official", apcer=False)}, a.out)
