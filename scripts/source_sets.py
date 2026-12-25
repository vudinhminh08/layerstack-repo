"""Sources of the experiments with other finger sources (Section III-E, Table tab:sources and the related supplementary
tables): one source list per source, each finger rendered once for every training code.

  python scripts/source_sets.py fvc    --fvc-root <dir holding FVC2004/> --db DB1_A --out data/sources/sources_db1.json
  python scripts/source_sets.py sfinge --fvc-root <dir holding FVC2002/ and FVC2004/> --out data/sources/sources_sfinge.json
  python scripts/source_sets.py model  --livdet2015 <root> --b-out data/sources/model_b --out data/sources/sources_model.json

fvc: first impression of fingers 1-100 of an FVC2004 dataset (DB1_A, DB2_A, DB3_A); the noise key is the finger name
(FVC2004DB1_A_17_1). sfinge: first impressions of fingers 1-100 of FVC2002 DB4_A and FVC2004 DB4_A (200 fingers).
model: the 200 model-built identities (`spoofgen.model_identities`), B written to <b-out>/MH_<k>.npz (noise key MH_<k>);
<b-out>/inputs.json keeps the fitted inputs (`fit_inputs`).
Each file maps the seven training codes to the same list of [noise key, source] pairs, for
`scripts/render_sets.py --sources <file>` (captures are read at 500 ppi, PAD_PPI, including DB3_A; the image + mask arm
renders the same lists with `--input-kind image_mask` and an image-input generator).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import sources as SRC  # noqa: E402

CODES = ["cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue"]


def model_sources(livdet2015: str, b_out: str) -> list:
    from spoofgen import model_identities as MI
    os.makedirs(b_out, exist_ok=True); out = []
    fpath = f"{b_out}/inputs.json"                        # also the --inputs of reproduce/figures.py identity
    if os.path.exists(fpath):
        fit = json.load(open(fpath))
    else:
        fit = MI.fit_inputs(livdet2015); json.dump(fit, open(fpath, "w"))
    for k in range(200):
        key = f"MH_{k:03d}"; path = os.path.abspath(f"{b_out}/{key}.npz")
        if not os.path.exists(path):
            ident = MI.build_identity(k, fit["shapes"], fit["periods"], fit["areas"])
            np.savez_compressed(path, B=MI.encode_identity(ident), support=ident["mask"] > 0.5)
        out.append([key, path])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["fvc", "sfinge", "model"])
    ap.add_argument("--fvc-root"); ap.add_argument("--db"); ap.add_argument("--livdet2015"); ap.add_argument("--b-out")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kind == "fvc":
        pairs = SRC.fvc_first_impressions(a.fvc_root, "FVC2004", a.db)
    elif a.kind == "sfinge":
        pairs = SRC.fvc_first_impressions(a.fvc_root, "FVC2002", "DB4_A") + SRC.fvc_first_impressions(a.fvc_root, "FVC2004", "DB4_A")
    else:
        pairs = model_sources(a.livdet2015, a.b_out)
    missing = [p for _, p in pairs if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} sources missing, e.g. {missing[0]}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({c: [list(x) for x in pairs] for c in CODES}, open(a.out, "w"), indent=1)
    print(f"{len(pairs)} sources x {len(CODES)} codes -> {a.out}")
