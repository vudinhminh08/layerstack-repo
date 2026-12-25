"""Assemble the cells read by reproduce/tab_fidelity.py from the outputs of scripts/fidelity_cells.py and the TSTR table.

  python scripts/fidelity_table_input.py --fidelity cells/*.json --tstr results/tab_tstr_main_results.json \
      --out results/fidelity_cells.json

--fidelity: files {code: {arm: {"kid": {...}, "fid": ..., "prdc": {...}}}} written by scripts/fidelity_cells.py, with the
arms ours_g1, ours_g2, ours_g3, abbas_retrained, abbas_released and floor for each of the seven training combinations.
Our cell takes the median over the three generator seeds of each metric (FID, KID x 10^3, precision, recall, density,
coverage); the AUC of every cell is the run median of Table S-tab:tstr_main_results. Missing arms or codes are errors.
"""
import argparse
import json
import os
from statistics import median

MATS = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
OURS = ["ours_g1", "ours_g2", "ours_g3"]
OTHERS = ["abbas_retrained", "abbas_released", "floor"]
PRDC = ["precision", "recall", "density", "coverage"]


def flat(x: dict) -> dict:
    return {"fid": float(x["fid"]), "kid": float(x["kid"]["kid_x1000"]), **{k: float(x["prdc"][k]) for k in PRDC}}


def cells(fidelity: dict, tstr: dict) -> list:
    rows = []
    for m in MATS:
        if m not in fidelity:
            raise KeyError(f"no fidelity results for {m}")
        missing = [a for a in OURS + OTHERS if a not in fidelity[m]]
        if missing:
            raise KeyError(f"{m}: missing arms {missing}")
        seeds = [flat(fidelity[m][a]) for a in OURS]
        arms = {"ours": {k: median(s[k] for s in seeds) for k in seeds[0]}}
        arms.update({a: flat(fidelity[m][a]) for a in OTHERS})
        for arm, v in arms.items():
            rows.append({"m": m, "arm": arm, **v, "auc": float(tstr[m][arm]["median"])})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fidelity", nargs="+", required=True); ap.add_argument("--tstr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fid = {}
    for f in a.fidelity:
        for k, v in json.load(open(f)).items():
            fid.setdefault(k, {}).update(v)
    rows = cells(fid, json.load(open(a.tstr)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(rows, open(a.out, "w"), indent=1)
    print(f"{len(rows)} cells -> {a.out}")
