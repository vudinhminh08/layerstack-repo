"""CPU time to extract B (Supplementary Section S-VIII): median over images of the median of three timed repetitions
after one warm-up, for the first impression of the first 40 fingers of FVC2004 DB1_A.

  python scripts/benchmark_extractor.py --fvc2004 <FVC2004 root containing Dbs/DB1_A>
"""
import argparse
import os
import statistics
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import extractor as E  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--fvc2004", required=True); ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(); per = []
    for k in range(1, a.n + 1):
        im = cv2.imread(f"{a.fvc2004}/Dbs/DB1_A/{k}_1.tif", cv2.IMREAD_GRAYSCALE)
        E.encode_image(im, 500.0)                                    # warm-up
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); E.encode_image(im, 500.0); ts.append(time.perf_counter() - t0)
        per.append(statistics.median(ts))
    print(f"median extraction time: {statistics.median(per):.2f} s per finger over {len(per)} images")
