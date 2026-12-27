"""Table S-tab:source_contrast (and the B-versus-binary-map rows of S-tab:binary_map, Section IV-C): change in TSTR AUC
when the source fingers change from FVC2004 DB1_A to DB2_A or DB3_A.

change(arm) = median AUC with source X - median AUC with DB1_A, per combination. Delta = |change(image + mask)| -
|change(ours)| (or |change(binary)| - |change(ours)|), with a 95 % interval from 2,000 resamples (seed 11) in which the
same subject weights are applied to the four sets of runs and each set's runs are resampled by generator-seed group.

Arms (layout keys "sources/<arm>_g<k>"): ours_db1/2/3, imask_db1/2/3, and optionally binary_db1/2/3.
"""
import argparse

import numpy as np

from common import ALL11, Arms, dump, stats


def contrast(a1, a2, b1, b2, seed=11, n_boot=2000):
    S = {"a1": a1, "a2": a2, "b1": b1, "b2": b2}
    allr = [r for v in S.values() for r in v]; stats._check_same_test_set(allr); first = allr[0]
    med = {k: float(np.median([stats.auc(r.live, r.spoof) for r in v])) for k, v in S.items()}
    f = lambda m: abs(m["b1"] - m["b2"]) - abs(m["a1"] - m["a2"])  # noqa: E731
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        wl = stats._person_weights(first.live_people, rng); ws = stats._person_weights(first.spoof_people, rng)
        bs.append(f({k: stats._median_auc(stats._resample_runs(v, rng), wl, ws) for k, v in S.items()}))
    return med, {"diff": f(med), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--other", default="imask",
                    help="imask (Table S-tab:source_contrast) or binary (binary-map comparison)")
    ap.add_argument("--out", default="results/tab_source_contrast.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    g = lambda arm, c: [r for k in (1, 2, 3) for r in A.runs_of(f"sources/{arm}_g{k}", c, group=f"{arm}_g{k}", expect=10)]  # noqa: E731
    for X in ("db2", "db3"):
        out[X] = {}
        for c in ALL11:
            med, d = contrast(g("ours_db1", c), g(f"ours_{X}", c), g(f"{a.other}_db1", c), g(f"{a.other}_{X}", c))
            out[X][c] = {"change_ours": med["a2"] - med["a1"], f"change_{a.other}": med["b2"] - med["b1"], "delta": d}
            print(f"DB1->{X} {c:18s} ours {med['a2'] - med['a1']:+5.1f} {a.other} {med['b2'] - med['b1']:+5.1f} "
                  f"delta {d['diff']:+5.1f} [{d['lo']:+5.1f}; {d['hi']:+5.1f}]")
    dump(out, a.out)
