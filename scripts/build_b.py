"""Compute B for the LivDet2015 live captures of both splits (GreenBit, CrossMatch) and the real training spoof pool.

  python scripts/build_b.py --livdet2015 <LivDet2015 root> --out <B directory> [--workers 10]

Writes <out>/<split>/LivDet2015_<sensor>/<image>.npz with B (4 x 512 x 512, float16) and support (bool),
<out>/vocab.json, and <out>/spoof_cache_Training/<code>.npy (real training spoofs prepared like the live images, in
[-1, 1], float16) with index.json. Undecodable files are skipped and listed in <out>/skipped.json.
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

SENSORS = {"GreenBit": "gb", "CrossMatch": "cm"}
TRAIN_CODES = ("cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue")


def one_live(job):
    src, dst = job
    if os.path.exists(dst):
        return src, "exists"
    im = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return src, "unreadable"
    B, prep = E.encode_image(im, 500.0)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, B=B.astype(np.float16), support=prep.support)
    return src, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--livdet2015", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    jobs = []
    for split in ("Training", "Testing"):
        for sen in SENSORS:
            for p in sorted(glob.glob(f"{a.livdet2015}/{split}/{sen}/Live/*")):
                stem = os.path.splitext(os.path.basename(p))[0]
                jobs.append((p, f"{a.out}/{split}/LivDet2015_{sen}/{stem}.npz"))
    with Pool(a.workers) as pl:
        res = pl.map(one_live, jobs, chunksize=8)
    skipped = [s for s, r in res if r == "unreadable"]
    materials = sorted({f"{SENSORS[sen]}_{MATERIAL_NAMES[os.path.basename(d)]}" for sen in SENSORS
                        for split in ("Training", "Testing") for d in glob.glob(f"{a.livdet2015}/{split}/{sen}/Fake/*")})
    json.dump({"materials": materials, "sensors": [f"LivDet2015:{s}" for s in sorted(SENSORS)]}, open(f"{a.out}/vocab.json", "w"))
    out = f"{a.out}/spoof_cache_Training"; os.makedirs(out, exist_ok=True); idx = {}
    for sen, s in SENSORS.items():
        for d in sorted(glob.glob(f"{a.livdet2015}/Training/{sen}/Fake/*")):
            code = f"{s}_{MATERIAL_NAMES[os.path.basename(d)]}"
            with Pool(a.workers) as pl:
                arrs = pl.map(prepare_capture, sorted(glob.glob(f"{d}/*")))
            arrs = [x for x in arrs if x is not None]
            np.save(f"{out}/{code}.npy", np.stack(arrs)); idx[code] = [len(arrs), 512, 512]
    json.dump(idx, open(f"{out}/index.json", "w"))
    json.dump(skipped, open(f"{a.out}/skipped.json", "w"), indent=1)
    print(f"B: {sum(r == 'ok' for _, r in res)} written, {len(skipped)} unreadable; spoof pool {idx}")


if __name__ == "__main__":
    main()
