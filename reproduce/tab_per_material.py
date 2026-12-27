"""Table S-tab:per_material: AUC (%) of per-material detectors, each trained on the synthetic spoofs of one domain only
(`python -m spoofgen.pad.train --codes <code>`), with the floor, direct rendering (`spoofgen.direct`) and our spoofs
(3 generator seeds x detector seeds 1-5; floor and direct rendering: detector seeds 1-10), Delta = ours - direct with a 95 % interval (seed 3), and the shared detector of
Table S-tab:tstr_main_results. For the four combinations held out from training, the range of the per-material detectors
of the same sensor is reported.

Arms (layout keys "per_material/<arm>/<code>"): ours_g1..3, direct, floor; "shared" uses the arms of the main table.
"""
import argparse

from common import ALL11, TRAIN7, Arms, dump, stats

OURS = ["ours_g1", "ours_g2", "ours_g3"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_per_material.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {"trained": {}, "held_out": {}}
    pm = lambda arm, code, combo: A.runs_of(f"per_material/{arm}/{code}", combo, group=arm,  # noqa: E731
                                            expect=5 if arm in OURS else 10)
    for m in TRAIN7:
        ours = [r for x in OURS for r in pm(x, m, m)]; di, fl = pm("direct", m, m), pm("floor", m, m)
        shared = A.pooled(OURS, m, expect=10)
        r = {"ours": stats.bootstrap_median(ours, seed=1), "direct": stats.bootstrap_median(di, seed=1),
             "floor": stats.bootstrap_median(fl, seed=2), "shared": stats.bootstrap_median(shared, seed=1),
             "ours_minus_direct": stats.bootstrap_diff(ours, di, seed=3), "ours_minus_floor": stats.bootstrap_diff(ours, fl, seed=3),
             "ours_minus_shared": stats.bootstrap_diff(ours, shared, seed=3)}
        out["trained"][m] = r; d = r["ours_minus_direct"]
        print(f"{m:14s} floor {r['floor']['median']:5.1f} direct {r['direct']['median']:5.1f} ours {r['ours']['median']:5.1f} "
              f"delta {d['diff']:+.1f} [{d['lo']:+.1f}; {d['hi']:+.1f}] shared {r['shared']['median']:5.1f}")
    for c in ALL11[7:]:
        s = c.split("_")[0]
        per = {m: stats.bootstrap_median([r for x in OURS for r in pm(x, m, c)], seed=1)["median"] for m in TRAIN7 if m.startswith(s)}
        out["held_out"][c] = {"per_material": per, "shared": stats.bootstrap_median(A.pooled(OURS, c, expect=10), seed=1)}
        print(f"{c:18s} per-material {min(per.values()):.1f}-{max(per.values()):.1f} shared {out['held_out'][c]['shared']['median']:.1f}")
    dump(out, a.out)
