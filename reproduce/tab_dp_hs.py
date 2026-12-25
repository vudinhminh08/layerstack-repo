"""Table S-tab:dp_hs: TSTR on LivDet2015 Digital Persona (dp) and Hi Scan (hs). Generators retrained per sensor with
the same recipe (3 seeds per sensor); one detector pools the eight domains, 10 detector seeds per generator-seed pair.
Two subjects per sensor (200 live images) form a live validation set, excluded from generator and detector training;
each run scores it (material "val_live"). APCER uses the threshold at 1 % BPCER on the live validation scores of the
run's own sensor, fixed before testing; the test BPCER at that threshold is also reported (medians of the three
generator-seed medians).

Arms (layout keys prefixed "dp_hs/"): ours_g1..3, floor, ceiling."""
import argparse
import csv

import numpy as np

from common import Arms, dump, stats

COMBOS = ["dp_ecoflex", "dp_gelatin", "dp_latex", "dp_woodglue", "dp_liquid_ecoflex", "dp_rtv",
          "hs_ecoflex", "hs_gelatin", "hs_latex", "hs_woodglue", "hs_liquid_ecoflex", "hs_rtv"]
OURS = ["ours_g1", "ours_g2", "ours_g3"]


def apcer_validation(paths, combo, bpcer):
    s = combo.split("_")[0]; res = []
    for p in paths:
        val, live, sp = [], [], []
        for r in csv.DictReader(open(p)):
            if r.get("sensor", r.get("cam_bien")) != s:
                continue
            m = r.get("material", r.get("vat_lieu"))
            (val if m == "val_live" else live if m == "live" else sp if m == combo else []).append(float(r["p_spoof"]))
        o = np.sort(np.asarray(val))[::-1]; t = o[min(int(np.floor(bpcer * len(o))), len(o) - 1)]
        res.append((100 * float(np.mean(np.asarray(sp) <= t)), 100 * float(np.mean(np.asarray(live) > t))))
    return {"apcer": float(np.median([x for x, _ in res])), "bpcer_test": float(np.median([y for _, y in res]))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_dp_hs.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    for c in COMBOS:
        g = lambda arm: A.runs_of(f"dp_hs/{arm}", c, group=arm)  # noqa: E731
        ours = [r for x in OURS for r in g(x)]; fl, ce = g("floor"), g("ceiling")
        r = {"ours": stats.bootstrap_median(ours, seed=1), "floor": stats.bootstrap_median(fl, seed=2),
             "ceiling": stats.bootstrap_median(ce, seed=2), "ours_minus_floor": stats.bootstrap_diff(ours, fl, seed=3),
             "ours_minus_ceiling": stats.bootstrap_diff(ours, ce, seed=3)}
        for b in (0.01, 0.05):
            per = [apcer_validation(A.paths(f"dp_hs/{x}"), c, b) for x in OURS]
            r[f"validation_threshold_{b}"] = {k: float(np.median([p[k] for p in per])) for k in ("apcer", "bpcer_test")}
        out[c] = r
        v = r["validation_threshold_0.01"]
        print(f"{c:18s} floor {r['floor']['median']:5.1f} ours {r['ours']['median']:5.1f} ceiling {r['ceiling']['median']:5.1f} "
              f"APCER(val 1%) {v['apcer']:5.1f} BPCER test {v['bpcer_test']:.1f}")
    dump(out, a.out)
