"""One-channel generator inputs of the input variants for every LivDet2015 live capture (training and testing):
<out>/<split>/LivDet2015_<sensor>/<image>.npy with shape (1, 512, 512), float16 values.

  python scripts/build_inputs.py --livdet2015 <root> --kind image --out data/input_image      (image-input variant)
  NBIS_BIN=<nbis/bin> python scripts/build_inputs.py --livdet2015 <root> --kind binary --out data/input_binary
The image + mask arm does not need training inputs (the image-input generators render masked images).
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.sources import encode_capture  # noqa: E402


def one(job):
    src, dst, kind = job
    if os.path.exists(dst):
        return
    try:
        x = encode_capture(src, kind)
    except ValueError:
        return                                                     # undecodable capture: skipped, as for B
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst, x.astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--livdet2015", required=True); ap.add_argument("--kind", choices=["image", "image_mask", "binary"], required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sensors", default="GreenBit,CrossMatch"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(p, f"{a.out}/{split}/LivDet2015_{sen}/{os.path.splitext(os.path.basename(p))[0]}.npy", a.kind)
            for split in ("Training", "Testing") for sen in a.sensors.split(",")
            for p in sorted(glob.glob(f"{a.livdet2015}/{split}/{sen}/Live/*"))]
    with Pool(a.workers) as pl:
        pl.map(one, jobs, chunksize=8)
    print(f"{len(jobs)} captures processed into {a.out}")
