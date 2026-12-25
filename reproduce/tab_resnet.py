"""Table S-tab:resnet: TSTR AUC (%) with an ImageNet-pretrained ResNet-50 detector (`--backbone resnet50`) under the
protocol of Table S-tab:tstr_main_results; 5 detector seeds per arm (ours: 3 generator seeds x 5). Arms: ours_g1..3,
floor, abbas_retrained, ceiling (layout keys prefixed "resnet50/")."""
import argparse

from common import ALL11, Arms, dump, stats

OURS = ["ours_g1", "ours_g2", "ours_g3"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs/resnet50"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_resnet.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout, detector="resnet50"); out = {}
    for c in ALL11:
        g = lambda arm: A.runs_of(f"resnet50/{arm}", c, group=arm)  # noqa: E731
        ours = [r for x in OURS for r in g(x)]; fl, ab, ce = g("floor"), g("abbas_retrained"), g("ceiling")
        assert len(ours) == 15 and len(fl) == len(ab) == len(ce) == 5, c
        r = {"ours": stats.bootstrap_median(ours, seed=1), "floor": stats.bootstrap_median(fl, seed=2),
             "abbas_retrained": stats.bootstrap_median(ab, seed=1), "ceiling": stats.bootstrap_median(ce, seed=2),
             "ours_minus_floor": stats.bootstrap_diff(ours, fl, seed=3), "ours_minus_abbas": stats.bootstrap_diff(ours, ab, seed=3)}
        out[c] = r
        print(f"{c:18s} floor {r['floor']['median']:5.1f} abbas {r['abbas_retrained']['median']:5.1f} ours {r['ours']['median']:5.1f} "
              f"[{r['ours']['lo']:.1f}; {r['ours']['hi']:.1f}] ceiling {r['ceiling']['median']:5.1f}")
    dump(out, a.out)
