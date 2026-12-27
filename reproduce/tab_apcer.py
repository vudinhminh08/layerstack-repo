"""Table S-tab:apcer: APCER (%) on LivDet2015 at BPCER 1 % and 5 % (thresholds set on the testing scores of each run,
i.e. oracle operating points), median over runs, for the arms of Table S-tab:tstr_main_results."""
import argparse

from common import ALL11, Arms, dump, stats

OURS = ["ours_g1", "ours_g2", "ours_g3"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_apcer.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    for c in ALL11:
        arms = {"floor": A.runs_of("floor", c, expect=10), "abbas_retrained": A.runs_of("abbas_retrained", c, expect=10),
                "ours": A.pooled(OURS, c, expect=10), "ceiling": A.runs_of("ceiling", c, expect=10)}
        out[c] = {k: {str(b): stats.median_apcer(v, b) for b in (0.01, 0.05)} for k, v in arms.items()}
        print(c, " | ".join(f"{k} {v['0.01']:.1f}/{v['0.05']:.1f}" for k, v in out[c].items()))
    dump(out, a.out)
