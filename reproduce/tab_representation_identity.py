"""Table S-tab:representation_identity: verification with the four-channel map B read by the compact embedding reader
(`spoofgen.reader`), the same reader architecture on raw images, and the minutiae matchers BOZORTH3 and SourceAFIS.

Protocols (Supplementary Section S-IV): seven FVC subsets acquired with real sensors (FVC2000 DB1A-DB3A, FVC2002
DB1A-DB2A, FVC2004 DB2A-DB3A; pooled TMR at FMR 1 % / 0.1 %), the SD302 test split (FMR 0.1 % / 0.01 %) and N2N Plain
(plain impressions of 40 subjects against their rolled impressions; FMR 0.1 % / 0.01 %). Thresholds are chosen on each
set; learned-reader results are means over three reader seeds, the matchers are deterministic.

Inputs: --reader-b and --reader-raw: directories holding result_p3b.json and result_test.json of the reader evaluation
(systems --system-b, --system-raw); --matchers: result JSON of the classic matchers.
"""
import argparse
import json
import os

import numpy as np


def reader_row(d, system):
    p3 = json.load(open(f"{d}/result_p3b.json"))["P3b_gop_7_bo_that"]["tar"]
    te = json.load(open(f"{d}/result_test.json"))
    mean = lambda P, f: float(np.mean([s["at"][f]["tar"] for s in te[P]["ket_qua"][system]["theo_seed"]]))  # noqa: E731
    return {"fvc": (p3[f"{system} @ 0.01"]["tb"], p3[f"{system} @ 0.001"]["tb"]),
            "sd302": (mean("P1", "0.001"), mean("P1", "0.0001")), "n2n": (mean("P2", "0.001"), mean("P2", "0.0001"))}


def matcher_row(r, name):
    g = r["P3b_gop_7_bo_that"]
    get = lambda P, f: (r[P][name][f]["tar"] if name in r[P] else r[P]["ket_qua"][name][f]["tar"])  # noqa: E731
    g = g.get("tar", g)
    fvc = (g[f"{name} @ 0.01"]["tb"], g[f"{name} @ 0.001"]["tb"])
    return {"fvc": fvc, "sd302": (get("P1", "0.001"), get("P1", "0.0001")), "n2n": (get("P2", "0.001"), get("P2", "0.0001"))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reader-b", required=True); ap.add_argument("--reader-raw", required=True); ap.add_argument("--matchers", required=True)
    ap.add_argument("--system-b", default="v3_b4s2_t2ds"); ap.add_argument("--system-raw", default="v3_rawself_t2ds")
    ap.add_argument("--paired", help="paired-difference JSON of B - raw image on the pooled FVC subsets (optional)")
    ap.add_argument("--out", default="results/tab_representation_identity.json")
    a = ap.parse_args(); m = json.load(open(a.matchers))
    out = {"B": reader_row(a.reader_b, a.system_b), "raw_image": reader_row(a.reader_raw, a.system_raw),
           "bozorth3": matcher_row(m, "bozorth3"), "sourceafis": matcher_row(m, "sourceafis")}
    for k, v in out.items():
        print(f"{k:11s} FVC {100 * v['fvc'][0]:.1f} / {100 * v['fvc'][1]:.1f}  SD302 {100 * v['sd302'][0]:.1f} / {100 * v['sd302'][1]:.1f}  "
              f"N2N {100 * v['n2n'][0]:.1f} / {100 * v['n2n'][1]:.1f}")
    if a.paired:
        h = json.load(open(a.paired))["P3b_gop_7_bo"]
        out["paired_b_minus_raw"] = {f: h[f"{a.system_b} - {a.system_raw} @ {f}"] for f in ("0.01", "0.001")}
        for f, v in out["paired_b_minus_raw"].items():
            print(f"B - raw @ FMR {f}: {100 * v['hieu']:+.2f} [{100 * v['ktc'][0]:+.2f}; {100 * v['ktc'][1]:+.2f}]")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
