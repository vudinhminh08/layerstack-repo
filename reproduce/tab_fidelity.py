"""Tables S-tab:fidelity_vs_utility and tab:fid28 (appendix), Figure S-fig:fid_auc: fidelity to the real testing spoofs
versus PAD utility for 28 cells = 7 combinations x {ours, retrained baseline, released weights, floor}.

Input cells JSON: list of {"m": code, "arm": ours|abbas_retrained|abbas_released|floor, "fid", "kid", "auc",
optionally "precision", "recall", "density", "coverage"}; ours = medians over the three generator seeds of FID and KID
(`spoofgen.fidelity`), AUC = run medians of Table S-tab:tstr_main_results. Reported: the cells, pooled Spearman
correlation of AUC with FID and with KID (ranks with ties averaged) and a 95 % interval from 2,000 resamples of the
seven combinations (each draw keeps all arms of a combination; Python random.Random(20261105)), the same over the 14
cells of the two trained generators, and the combinations where, between ours and the retrained baseline, the source
closer to the real spoofs is the less useful one.
"""
import argparse
import json
import os
import random
from statistics import correlation

MATS = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]


def rank(v):
    return [1 + sum(x < y for x in v) + (sum(x == y for x in v) - 1) / 2 for y in v]


def spearman(x, y):
    return correlation(rank(x), rank(y))


def interval(rows, col, B=2000, seed=20261105):
    rng = random.Random(seed); by = {m: [r for r in rows if r["m"] == m] for m in MATS}; bs = []
    for _ in range(B):
        rr = [r for m in (rng.choice(MATS) for _ in MATS) for r in by[m]]
        x, y = [r[col] for r in rr], [r["auc"] for r in rr]
        if len(set(x)) > 1 and len(set(y)) > 1:
            bs.append(spearman(x, y))
    bs.sort(); return bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]


def wrong_direction(rows, col, a="ours", b="abbas_retrained"):
    out = []
    for m in MATS:
        t = next(r for r in rows if r["m"] == m and r["arm"] == a); s = next(r for r in rows if r["m"] == m and r["arm"] == b)
        if (t[col] < s[col]) != (t["auc"] > s["auc"]):
            out.append(m)
    return out


def summary(rows):
    return {c: {"rho": spearman([r[c] for r in rows], [r["auc"] for r in rows]), "interval": interval(rows, c),
                "wrong_direction": wrong_direction(rows, c)} for c in ("fid", "kid")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True); ap.add_argument("--out", default="results/tab_fidelity.json")
    a = ap.parse_args()
    rows = json.load(open(a.cells)); rows = rows["o"] if isinstance(rows, dict) else rows
    alias = {"ta": "ours", "abbashh": "abbas_retrained", "abbaspub": "abbas_released", "live": "floor"}
    for r in rows:
        r["arm"] = alias.get(r["arm"], r["arm"])
    out = {"cells": rows, "pooled_28": summary(rows), "trained_14": summary([r for r in rows if r["arm"] in ("ours", "abbas_retrained")])}
    for k in ("pooled_28", "trained_14"):
        for c, v in out[k].items():
            print(f"{k} {c}: rho {v['rho']:+.2f} [{v['interval'][0]:+.2f}; {v['interval'][1]:+.2f}] wrong direction {len(v['wrong_direction'])}/7 {v['wrong_direction']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
