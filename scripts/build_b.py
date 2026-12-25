"""Compute B for the LivDet2015 live captures of both splits and the real training spoof pool of the chosen sensors.

  python scripts/build_b.py --livdet2015 <LivDet2015 root> --out <B directory> [--workers 10]
  python scripts/build_b.py --livdet2015 <root> --out data/b_hs --sensors Hi_Scan --exclude-subjects <s1>,<s2>

Default sensors: GreenBit and CrossMatch (500 ppi). Digital_Persona is read at 500 ppi and Hi_Scan at 1000 ppi; the
validation subjects of Table S-tab:dp_hs (`spoofgen.pad.dp_hs.choose_validation`) are excluded with --exclude-subjects.

Writes <out>/<split>/LivDet2015_<sensor>/<image>.npz with B (4 x 512 x 512, float16) and support (bool),
<out>/vocab.json, and <out>/spoof_cache_Training/<code>.npy (real training spoofs prepared like the live images, in
[-1, 1], float16) with index.json. Undecodable files are skipped and listed in <out>/skipped.json. <out>/build.json
records the sensors and excluded subjects; an existing output built with other settings is refused, and the script
fails if a B file of an excluded subject is present in the training split.
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import extractor as E  # noqa: E402
from spoofgen.pad.data import MATERIAL_NAMES, prepare_capture  # noqa: E402

SENSORS = {"GreenBit": "gb", "CrossMatch": "cm", "Digital_Persona": "dp", "Hi_Scan": "hs"}
PPI = {"GreenBit": 500.0, "CrossMatch": 500.0, "Digital_Persona": 500.0, "Hi_Scan": 1000.0}


def one_live(job):
    src, dst, ppi = job
    if os.path.exists(dst):
        return src, "exists"
    im = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return src, "unreadable"
    B, prep = E.encode_image(im, ppi)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, B=B.astype(np.float16), support=prep.support)
    return src, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--livdet2015", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sensors", default="GreenBit,CrossMatch")
    ap.add_argument("--exclude-subjects", default="", help="comma-separated subjects left out of the training split")
    a = ap.parse_args()
    sensors = [s for s in a.sensors.split(",") if s]; excl = {s for s in a.exclude_subjects.split(",") if s}
    manifest = {"sensors": sorted(sensors), "exclude_subjects": sorted(excl)}
    mpath = f"{a.out}/build.json"
    if os.path.exists(mpath) and json.load(open(mpath)) != manifest:
        sys.exit(f"{a.out} was built with {json.load(open(mpath))}, not {manifest}: use a new output directory")
    os.makedirs(a.out, exist_ok=True); json.dump(manifest, open(mpath, "w"))
    keep = lambda p, split: split != "Training" or os.path.basename(p).split("_")[0] not in excl  # noqa: E731
    jobs = []
    for split in ("Training", "Testing"):
        for sen in sensors:
            for p in sorted(glob.glob(f"{a.livdet2015}/{split}/{sen}/Live/*")):
                if keep(p, split):
                    stem = os.path.splitext(os.path.basename(p))[0]
                    jobs.append((p, f"{a.out}/{split}/LivDet2015_{sen}/{stem}.npz", PPI[sen]))
    with Pool(a.workers) as pl:
        res = pl.map(one_live, jobs, chunksize=8)
    leaked = [f for sen in sensors for f in glob.glob(f"{a.out}/Training/LivDet2015_{sen}/*.npz")
              if os.path.basename(f).split("_")[0] in excl]
    if leaked:
        sys.exit(f"{len(leaked)} training B files of excluded subjects present, e.g. {leaked[0]}")
    skipped = [s for s, r in res if r == "unreadable"]
    materials = sorted({f"{SENSORS[sen]}_{MATERIAL_NAMES[os.path.basename(d)]}" for sen in sensors
                        for split in ("Training", "Testing") for d in glob.glob(f"{a.livdet2015}/{split}/{sen}/Fake/*")})
    json.dump({"materials": materials, "sensors": [f"LivDet2015:{s}" for s in sorted(sensors)]}, open(f"{a.out}/vocab.json", "w"))
    out = f"{a.out}/spoof_cache_Training"; os.makedirs(out, exist_ok=True); idx = {}
    from functools import partial
    for sen in sensors:
        s = SENSORS[sen]
        for d in sorted(glob.glob(f"{a.livdet2015}/Training/{sen}/Fake/*")):
            code = f"{s}_{MATERIAL_NAMES[os.path.basename(d)]}"
            files = [p for p in sorted(glob.glob(f"{d}/*")) if keep(p, "Training")]
            with Pool(a.workers) as pl:
                arrs = pl.map(partial(prepare_capture, ppi=PPI[sen]), files)
            arrs = [x for x in arrs if x is not None]
            np.save(f"{out}/{code}.npy", np.stack(arrs)); idx[code] = [len(arrs), 512, 512]
    json.dump(idx, open(f"{out}/index.json", "w"))
    json.dump(skipped, open(f"{a.out}/skipped.json", "w"), indent=1)
    print(f"B: {sum(r == 'ok' for _, r in res)} written, {len(skipped)} unreadable; spoof pool {idx}")


if __name__ == "__main__":
    main()
