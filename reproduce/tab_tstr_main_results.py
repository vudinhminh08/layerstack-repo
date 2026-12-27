"""Table S-tab:tstr_main_results (= tab:tstr_full): TSTR AUC (%) on LivDet2015 for every arm.

Arms (MoSFPAD-inspired detector, seeds 1-10; ours: 3 generator seeds x 10 detector seeds):
  ours_g1, ours_g2, ours_g3   synthetic spoofs of our three generators (checkpoint 20,000)
  floor                       the selected live images labelled as spoofs
  ceiling                     real training spoofs of the seven domains
  abbas_retrained             retrained per-material CycleGAN (one model per material)
  abbas_released              released CycleGAN weights of Abbas et al.
Reported: median AUC over runs; for ours a 95 % hierarchical bootstrap interval (seed 1); gap bridged from medians;
differences ours - floor and ours - retrained baseline with intervals (seed 3); medians of the floor, ceiling and
released weights with seed 2, of the retrained baseline with seed 1.

  python reproduce/tab_tstr_main_results.py [--runs runs] [--layout layout.json] [--out results/tab_tstr_main_results.json]
"""
import argparse

from common import ALL11, Arms, dump, stats

OURS = ["ours_g1", "ours_g2", "ours_g3"]


def table(A: Arms) -> dict:
    out = {}
    for c in ALL11:
        ours = A.pooled(OURS, c, expect=10)                   # 3 generator seeds x detector seeds 1..10
        fl, ce = A.runs_of("floor", c, expect=10), A.runs_of("ceiling", c, expect=10)
        rt, rl = A.runs_of("abbas_retrained", c, expect=10), A.runs_of("abbas_released", c, expect=10)
        r = {"ours": stats.bootstrap_median(ours, seed=1), "floor": stats.bootstrap_median(fl, seed=2),
             "ceiling": stats.bootstrap_median(ce, seed=2), "abbas_retrained": stats.bootstrap_median(rt, seed=1),
             "abbas_released": stats.bootstrap_median(rl, seed=2),
             "ours_minus_floor": stats.bootstrap_diff(ours, fl, seed=3),
             "ours_minus_abbas_retrained": stats.bootstrap_diff(ours, rt, seed=3)}
        r["gap_bridged"] = stats.gap_closure(r["ours"]["median"], r["floor"]["median"], r["ceiling"]["median"])
        out[c] = r
        print(f"{c:18s} floor {r['floor']['median']:5.1f} released {r['abbas_released']['median']:5.1f} "
              f"retrained {r['abbas_retrained']['median']:5.1f} ours {r['ours']['median']:5.1f} "
              f"[{r['ours']['lo']:.1f}; {r['ours']['hi']:.1f}] ceiling {r['ceiling']['median']:5.1f} gap {r['gap_bridged']:5.1f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_tstr_main_results.json")
    a = ap.parse_args()
    dump(table(Arms(a.runs, a.layout)), a.out)
