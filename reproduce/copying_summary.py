"""Source-capture copying (Section IV-D; Supplementary Section S-VII): summary of `spoofgen.copying` results on the
training-set spoofs of the seven combinations.

Input JSON {code: {arm: {"copy_rate", "mean_ratio", "authenticity"}}} with arms ours_g1..3 and abbas_retrained (each
arm generates one spoof per source live image; reference set = the generator's source live images). Reported: copy rate
and mean d1/d2 ratio per arm, authenticity (official implementation, VGG16 fc2), mean over our three seeds.
"""
import argparse
import json

import numpy as np

CODES = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
ALIAS = {"b20": "ours_g1", "b20g2": "ours_g2", "b20g3": "ours_g3", "abbashh": "abbas_retrained"}
KEYS = {"copy_rate": "ty_le_ghi_nho", "mean_ratio": "ti_so_tb", "authenticity": "authenticity_chinh_thuc"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="results/copying_summary.json")
    a = ap.parse_args(); raw = json.load(open(a.results)); out = {}
    for c in CODES:
        arms = raw[c].get("nhanh", raw[c])
        arms = {ALIAS.get(k, k): v for k, v in arms.items()}
        get = lambda arm, k: arms[arm][k] if k in arms[arm] else arms[arm][KEYS[k]]  # noqa: E731
        ours = ["ours_g1", "ours_g2", "ours_g3"]
        out[c] = {"ours_copy_rate": [get(x, "copy_rate") for x in ours], "ours_mean_ratio": float(np.mean([get(x, "mean_ratio") for x in ours])),
                  "ours_authenticity": float(np.mean([get(x, "authenticity") for x in ours])),
                  "abbas_copy_rate": get("abbas_retrained", "copy_rate"), "abbas_mean_ratio": get("abbas_retrained", "mean_ratio"),
                  "abbas_authenticity": get("abbas_retrained", "authenticity")}
        r = out[c]
        print(f"{c:14s} ours copies {max(r['ours_copy_rate']):.3f} ratio {r['ours_mean_ratio']:.2f} auth {r['ours_authenticity']:.2f} | "
              f"baseline copies {100 * r['abbas_copy_rate']:.1f} % ratio {r['abbas_mean_ratio']:.2f} auth {r['abbas_authenticity']:.2f}")
    json.dump(out, open(a.out, "w"), indent=1)
