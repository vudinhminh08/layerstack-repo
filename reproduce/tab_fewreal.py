"""Table S-tab:fewreal: APCER (%) at BPCER 1 % with 10 % of the real training spoofs (fixed subsets,
`--arm real --real-fraction 0.1 --subset-seed 0`), alone or with synthetic spoofs added, and with all real spoofs.

Arms (layout keys prefixed "fewreal/"): real10 (10 % real alone), real10_abbas (+ retrained baseline), real10_ours_g1..3
(+ our spoofs, 3 generator seeds x 10); "All real" is the ceiling of Table S-tab:apcer. Differences at BPCER 1 % with
95 % intervals (seed 3); an asterisk in the paper marks an interval that excludes zero for ours - 10 % real."""
import argparse

from common import ALL11, Arms, dump, stats

OURS = ["real10_ours_g1", "real10_ours_g2", "real10_ours_g3"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_fewreal.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    for c in ALL11:
        g = lambda arm: A.runs_of(f"fewreal/{arm}", c, group=arm, expect=10)  # noqa: E731
        ours = [r for x in OURS for r in g(x)]; it, ab = g("real10"), g("real10_abbas"); ce = A.runs_of("ceiling", c, expect=10)
        r = {"real10": stats.median_apcer(it, 0.01), "real10_abbas": stats.median_apcer(ab, 0.01),
             "real10_ours": stats.median_apcer(ours, 0.01), "all_real": stats.median_apcer(ce, 0.01),
             "ours_minus_real10": stats.bootstrap_diff_apcer(ours, it, 0.01, seed=3),
             "ours_minus_abbas": stats.bootstrap_diff_apcer(ours, ab, 0.01, seed=3),
             "abbas_minus_real10": stats.bootstrap_diff_apcer(ab, it, 0.01, seed=3)}
        out[c] = r
        d = r["ours_minus_real10"]
        print(f"{c:18s} 10% {r['real10']:5.1f} +abbas {r['real10_abbas']:5.1f} +ours {r['real10_ours']:5.1f} all {r['all_real']:5.1f} "
              f"| ours-10% {d['diff']:+.1f} [{d['lo']:+.1f}; {d['hi']:+.1f}]")
    dump(out, a.out)
