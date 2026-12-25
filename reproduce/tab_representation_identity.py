"""Table S-tab:representation_identity: verification with the four-channel map B read by the compact embedding reader
(`spoofgen.reader`), the same reader architecture on raw images, and the minutiae matchers BOZORTH3 and SourceAFIS.

Protocols (Supplementary Section S-IV): seven FVC subsets acquired with real sensors (FVC2000 DB1A-DB3A, FVC2002
DB1A-DB2A, FVC2004 DB2A-DB3A; pooled TMR at FMR 1 % / 0.1 %), the SD302 test split (FMR 0.1 % / 0.01 %) and N2N Plain
(plain impressions of 40 subjects against their rolled impressions; FMR 0.1 % / 0.01 %). Thresholds are chosen on each
set; learned-reader results are means over three reader seeds, the matchers are deterministic.

Input: --results JSON {"B": {...}, "raw_image": {...}, "bozorth3": {...}, "sourceafis": {...}}, each
{"fvc": {"0.01": tmr, "0.001": tmr}, "sd302": {"0.001": tmr, "0.0001": tmr}, "n2n": {...}} (reader rows: means over the
three reader seeds of `spoofgen.reader.evaluate`); optional "paired_b_minus_raw": {fmr: {"diff", "lo", "hi"}}.
"""
import argparse
import json
import os


def row(r, system):
    """r: {system: {"fvc": {fmr: tmr}, "sd302": {...}, "n2n": {...}}} with means over reader seeds where applicable."""
    x = r[system]
    return {"fvc": (x["fvc"]["0.01"], x["fvc"]["0.001"]), "sd302": (x["sd302"]["0.001"], x["sd302"]["0.0001"]),
            "n2n": (x["n2n"]["0.001"], x["n2n"]["0.0001"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True); ap.add_argument("--out", default="results/tab_representation_identity.json")
    a = ap.parse_args(); r = json.load(open(a.results))
    out = {k: row(r, k) for k in ("B", "raw_image", "bozorth3", "sourceafis")}
    for k, v in out.items():
        print(f"{k:11s} FVC {100 * v['fvc'][0]:.1f} / {100 * v['fvc'][1]:.1f}  SD302 {100 * v['sd302'][0]:.1f} / {100 * v['sd302'][1]:.1f}  "
              f"N2N {100 * v['n2n'][0]:.1f} / {100 * v['n2n'][1]:.1f}")
    if "paired_b_minus_raw" in r:
        out["paired_b_minus_raw"] = r["paired_b_minus_raw"]
        for f, v in out["paired_b_minus_raw"].items():
            print(f"B - raw @ FMR {f}: {100 * v['diff']:+.2f} [{100 * v['lo']:+.2f}; {100 * v['hi']:+.2f}]")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
