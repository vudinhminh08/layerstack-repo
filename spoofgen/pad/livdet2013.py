"""LivDet2013 CrossMatch (Section IV-C "PAD Utility on Real Attacks"; Supplementary Section S-V).

The frozen generators (checkpoint 20,000, three seeds) are applied without retraining. Official split: 1,250 live
and 250 real spoofs per material (body double, Play-Doh, latex, wood glue) on each side. Subject-disjoint re-split
(primary): the subjects of both official splits (live and spoof images) are pooled, sorted, and split 50/50 with
NumPy default_rng(20261118) (training gets floor(n/2) subjects). For each split, 1,000 source images are drawn
without replacement from its training live images (default_rng(20261117) on the list sorted by file name) and
assigned in drawing order, round robin, to the three CrossMatch codes (334/333/333). The bona fide class is the
training live set of the split; the ceiling uses its real training spoofs.

Set names (see `spoofgen.pad.data`): live_<side>_cm13, spoof_<side>_cm13_<material> (the ceiling reads
spoof_Training_cm13_<material>), synth_<arm>_<code>. Workflow per split directory:
  build_official / build_resplit -> write_floor -> scripts/render_sets.py --pad <dir> --ckpt ... --arm ours_g1 (the sources
  are captures, encoded on the fly) -> python -m spoofgen.pad.train --data <dir> --live-sets cm13
  --codes cm_bodydouble,cm_ecoflex,cm_playdoh --arm ours_g1 (ceiling: --arm real --codes cm13_bodydouble,cm13_latex,
  cm13_playdoh,cm13_woodglue).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from . import data as P

MATERIALS = {"bodydouble": "BodyDouble", "latex": "Latex", "playdoh": "Playdoh", "woodglue": "WoodGlue"}
CODES = ["cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
SPLIT_SEED = 20261118
SOURCE_SEED = 20261117
N_SOURCES = 1000


def official_paths(root: str, side: str):
    d = f"{root}/{'Training/CrossMatchTrain' if side == 'Training' else 'Testing/CrossMatchTest'}"
    return sorted(glob.glob(f"{d}/Live/*")), {v: sorted(glob.glob(f"{d}/Spoof/{s}/*")) for v, s in MATERIALS.items()}


def draw_sources(live_paths, seed: int = SOURCE_SEED, n: int = N_SOURCES, codes=CODES) -> dict:
    live = sorted(live_paths, key=lambda p: (os.path.basename(p), p))
    chosen = np.random.default_rng(seed).choice(len(live), n, replace=False)
    out = {c: [] for c in codes}
    for k, i in enumerate(chosen):
        out[codes[k % len(codes)]].append(live[int(i)])
    return out


def build_official(root: str, out_dir: str) -> dict:
    """Prepared sets of the official split and its source lists."""
    for side in ("Training", "Testing"):
        live, spoof = official_paths(root, side)
        P._write_captures(out_dir, f"live_{side}_cm13", live)
        for v, ps in spoof.items():
            P._write_captures(out_dir, f"spoof_{side}_cm13_{v}", ps)
    src = draw_sources(json.load(open(f"{out_dir}/live_Training_cm13.json"))["sources"])
    json.dump(src, open(f"{out_dir}/sources.json", "w"), indent=1)
    return src


def build_resplit(official_dir: str, out_dir: str) -> dict:
    """Subject-disjoint re-split built from the prepared sets of the official split (no re-preparation)."""
    os.makedirs(out_dir, exist_ok=True)
    kinds = ["live_{s}_cm13"] + [f"spoof_{{s}}_cm13_{v}" for v in MATERIALS]
    pooled = {}
    for k in kinds:
        rows, arrs = [], {}
        for side in ("Training", "Testing"):
            arr, meta = P.load_set(official_dir, k.format(s=side)); arrs[side] = arr
            rows += [(side, i, p, s) for i, (p, s) in enumerate(zip(meta["sources"], meta["subjects"]))]
        pooled[k] = (arrs, rows)
    subjects = sorted({r[3] for _, rows in pooled.values() for r in rows})
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(subjects))
    train = {subjects[int(i)] for i in perm[:len(subjects) // 2]}
    test = set(subjects) - train
    for k, (arrs, rows) in pooled.items():
        for side, keep in (("Training", train), ("Testing", test)):
            sel = [r for r in rows if r[3] in keep]
            P.write_set(out_dir, k.format(s=side), [np.asarray(arrs[r[0]][r[1]]) for r in sel], [r[2] for r in sel],
                        [r[3] for r in sel], from_official_side=[r[0] for r in sel])
    src = draw_sources(json.load(open(f"{out_dir}/live_Training_cm13.json"))["sources"])
    assert not {P.subject_of(p) for v in src.values() for p in v} & test
    json.dump(src, open(f"{out_dir}/sources.json", "w"), indent=1)
    json.dump(sorted(test), open(f"{out_dir}/test_subjects.json", "w"))
    return src


def write_floor(out_dir: str) -> None:
    """Floor sets synth_live_<code>: the prepared training live images selected as sources, labelled as spoofs."""
    src = json.load(open(f"{out_dir}/sources.json"))
    arr, meta = P.load_set(out_dir, "live_Training_cm13")
    pos = {p: i for i, p in enumerate(meta["sources"])}
    for code, paths in src.items():
        P.write_set(out_dir, f"synth_live_{code}", [np.asarray(arr[pos[p]]) for p in paths], paths)
