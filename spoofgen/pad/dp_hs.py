"""LivDet2015 Digital Persona (dp, 252 x 324 images, read at 500 ppi) and Hi Scan (hs, 1000 ppi, prepared at 500 ppi)
(Supplementary Section S-III, Table S-tab:dp_hs).

Two validation subjects, drawn with default_rng(20261201) among the Digital Persona training subjects that have both live
and spoof images, are removed from generator and detector training on both sensors (each sensor keeps 800 live training
images and 190 real training spoofs per material); their 200 live images per sensor form `live_Validation_<s>`. The TSTR
sources are disjoint: one permutation of the remaining training live images (default_rng(20261204)) is cut into four
consecutive blocks, one per training material, of the size of that material's real training spoofs; the floor uses the
same live images. One generator per sensor is trained on its own B directory (`scripts/build_b.py --sensors ...`) and
renders the B files of its sensor's sources: `build_sets` writes `<out>/sources_<s>.json` = {code: [B files]} for
`scripts/render_sets.py --sources`.

  python -m spoofgen.pad.dp_hs --livdet2015 <root> --b-dp <B dir dp> --b-hs <B dir hs> --out <pad dir>
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import data as P

SENSORS = {"dp": ("Digital_Persona", 500.0), "hs": ("Hi_Scan", 1000.0)}
TRAIN_MATERIALS = ["ecoflex", "gelatin", "latex", "woodglue"]
VAL_SEED, SOURCE_SEED = 20261201, 20261204


def choose_validation(livdet2015_root: str) -> list[str]:
    d = Path(livdet2015_root) / "Training" / "Digital_Persona"
    live = {P.subject_of(str(p)) for p in (d / "Live").iterdir()}
    spoof = {P.subject_of(str(p)) for f in (d / "Fake").iterdir() for p in f.iterdir()}
    both = sorted(live & spoof)
    return sorted(np.random.default_rng(VAL_SEED).choice(both, 2, replace=False).tolist())


def build_sets(livdet2015_root: str, out_dir: str, b_dirs: dict[str, str]) -> dict:
    """Prepared sets of both sensors, the validation subjects and the TSTR sources (B files in b_dirs[s])."""
    val = choose_validation(livdet2015_root); report = {"validation_subjects": val}
    for s, (sen, ppi) in SENSORS.items():
        tr, te = Path(livdet2015_root) / "Training" / sen, Path(livdet2015_root) / "Testing" / sen
        live_tr = sorted(str(p) for p in (tr / "Live").iterdir())
        prep = lambda name, paths: P._write_captures(out_dir, name, paths, ppi=ppi)  # noqa: E731
        prep(f"live_Training_{s}", [p for p in live_tr if P.subject_of(p) not in val])
        prep(f"live_Validation_{s}", [p for p in live_tr if P.subject_of(p) in val])
        prep(f"live_Testing_{s}", sorted(str(p) for p in (te / "Live").iterdir()))
        for d in sorted((te / "Fake").iterdir()):
            prep(f"spoof_Testing_{s}_{P.MATERIAL_NAMES[d.name]}", sorted(str(p) for p in d.iterdir()))
        sizes = {}
        for d in sorted((tr / "Fake").iterdir()):
            m = P.MATERIAL_NAMES[d.name]
            prep(f"real_Training_{s}_{m}", sorted(str(p) for p in d.iterdir() if P.subject_of(str(p)) not in val))
            sizes[m] = len(json.load(open(f"{out_dir}/real_Training_{s}_{m}.json"))["sources"])
        arr, meta = P.load_set(out_dir, f"live_Training_{s}")
        perm = np.random.default_rng(SOURCE_SEED).permutation(len(meta["sources"])); start = 0; src = {}
        for m in TRAIN_MATERIALS:
            ix = sorted(perm[start:start + sizes[m]].tolist()); start += sizes[m]
            src[f"{s}_{m}"] = [meta["sources"][i] for i in ix]
            P.write_set(out_dir, f"synth_live_{s}_{m}", [np.asarray(arr[i]) for i in ix], src[f"{s}_{m}"])
        b = {}
        for code, caps in src.items():
            b[code] = [f"{b_dirs[s]}/Training/LivDet2015_{sen}/{os.path.splitext(os.path.basename(p))[0]}.npz" for p in caps]
            missing = [x for x in b[code] if not os.path.exists(x)]
            if missing:
                raise FileNotFoundError(f"{len(missing)} B files of {code} missing, e.g. {missing[0]} (run scripts/build_b.py)")
        json.dump(b, open(f"{out_dir}/sources_{s}.json", "w"), indent=1)
        report[s] = src
    json.dump(report, open(f"{out_dir}/sources_dp_hs.json", "w"), indent=1)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--livdet2015", required=True); ap.add_argument("--b-dp", required=True)
    ap.add_argument("--b-hs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = build_sets(a.livdet2015, a.out, {"dp": a.b_dp, "hs": a.b_hs})
    print("validation subjects:", r["validation_subjects"])
