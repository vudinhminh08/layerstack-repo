"""Table S-tab:binary_map (fidelity part): generator input B versus a binary ridge map, for spoofs rendered from four
external finger sources (FVC2004 DB1_A, DB2_A, DB3_A, SFinGe) by three generator seeds per input, compared with the real
LivDet2015 testing spoofs of the target material.

Input: per-cell fidelity JSON {"<source>|<code>": {"kid_ours": {...}, "kid_binary": {...}, "fid_ours": x, "fid_binary": x}}
where each KID entry is the output of `spoofgen.fidelity.kid` (KID x 10^3 in "kid_x1000", subset standard deviation of
MMD^2 in "subset_sd"). Reported per source and over the 28 cells: mean KID of each input, number of codes where B has
the lower KID, a clearly lower KID (Delta below -2 sqrt(sd_B^2 + sd_bin^2), sd over the 100 subsets, x 10^3) and the
lower FID. The PAD and identity parts of the comparison are in tab_source_contrast.py (--other binary), the binary-map
arms of tab_sources-style runs, and tab_identity_main.py with binary-map spoofs.
"""
import argparse
import json
import math
import os

import numpy as np

SOURCES = ["DB1", "DB2", "DB3", "SFinGe"]
MATS = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]


def kid_val(k):
    return k["kid_x1000"] if "kid_x1000" in k else k["mean_mmd2_x1000"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True); ap.add_argument("--out", default="results/tab_binary_map.json")
    a = ap.parse_args()
    cells = json.load(open(a.cells))
    want = sorted(f"{src}|{m}" for src in SOURCES for m in MATS)
    if sorted(cells) != want:
        raise SystemExit(f"cells must be exactly the 28 source|code pairs; missing {sorted(set(want) - set(cells))}, "
                         f"extra {sorted(set(cells) - set(want))}")
    out = {}
    for src in SOURCES + ["all"]:
        keys = [k for k in cells if src == "all" or k.split("|")[0] == src]
        kb, kn, lower, clear, fid_lower = [], [], 0, 0, 0
        for k in keys:
            c = cells[k]; ko, kbin = c["kid_ours"], c["kid_binary"]
            d = kid_val(ko) - kid_val(kbin); s = 2 * math.hypot(ko["subset_sd"] * 1000, kbin["subset_sd"] * 1000)
            kb.append(kid_val(ko)); kn.append(kid_val(kbin)); lower += d < 0; clear += d < -s
            fid_lower += c["fid_ours"] < c["fid_binary"]
        out[src] = {"mean_kid_b": float(np.mean(kb)), "mean_kid_binary": float(np.mean(kn)), "n": len(keys),
                    "kid_lower": int(lower), "kid_clearly_lower": int(clear), "fid_lower": int(fid_lower)}
        r = out[src]
        print(f"{src:7s} KID {r['mean_kid_b']:.1f} vs {r['mean_kid_binary']:.1f} | lower {r['kid_lower']}/{r['n']} clear {r['kid_clearly_lower']}/{r['n']} FID {r['fid_lower']}/{r['n']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
