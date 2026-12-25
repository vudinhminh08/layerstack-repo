"""Render the synthetic spoof class of one arm for TSTR: one spoof per selected source of each training domain.

  python scripts/render_sets.py --pad <pad dir> --ckpt <generator checkpoint> --arm ours_g1 [--input-dir <dir>]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.pad import data as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--input-dir", default="", help="one-channel input of an input variant (image, binary map)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sources = json.load(open(f"{a.pad}/sources.json"))
    for m, src in sources.items():
        imgs = P.render_set(a.ckpt, src, m, a.device, a.input_dir or None)
        P.write_set(a.pad, f"synth_{a.arm}_{m}", imgs, src, ckpt=a.ckpt)
        print(a.arm, m, len(imgs), flush=True)


if __name__ == "__main__":
    main()
