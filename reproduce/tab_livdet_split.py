"""Table S-tab:livdet_split: LivDet2015 GreenBit and CrossMatch images per split (live used / total; spoofs per
material). An image is used when it can be decoded (OpenCV, grayscale)."""
import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.pad.data import MATERIAL_NAMES  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--livdet2015", required=True)
    ap.add_argument("--out", default="results/tab_livdet_split.json")
    a = ap.parse_args(); out = {}
    for split in ("Training", "Testing"):
        for sen in ("GreenBit", "CrossMatch"):
            live = sorted(glob.glob(f"{a.livdet2015}/{split}/{sen}/Live/*"))
            used = sum(cv2.imread(p, cv2.IMREAD_GRAYSCALE) is not None for p in live)
            spoof = {MATERIAL_NAMES[os.path.basename(d)]: sum(cv2.imread(p, cv2.IMREAD_GRAYSCALE) is not None for p in glob.glob(f"{d}/*"))
                     for d in sorted(glob.glob(f"{a.livdet2015}/{split}/{sen}/Fake/*"))}
            out[f"{split}|{sen}"] = {"live_used": used, "live_total": len(live), "spoofs": spoof}
            print(split, sen, f"{used}/{len(live)}", spoof)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
