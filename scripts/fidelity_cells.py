"""Fidelity of synthetic spoof sets to real spoofs (inputs of tab_fidelity.py and tab_binary_map.py).

  python scripts/fidelity_cells.py --real <dir of real spoof PNGs> --arm ours_g1=<dir> --arm ours_g2=<dir> ... \\
      --key gb_latex --out cells/gb_latex.json [--weights <inception weights>]

For each arm: Inception features (`spoofgen.fidelity.inception_features`), KID x 10^3 over 100 subsets, FID and PRDC
(k = 5) against the real set. Our arm in the paper's tables is the median over the three generator seeds.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import fidelity as FI  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True); ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--weights"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    feats = lambda d: FI.inception_features(sorted(glob.glob(f"{d}/*.png")), device=a.device, weights_path=a.weights)  # noqa: E731
    fr = feats(a.real); out = {}
    for spec in a.arm:
        name, d = spec.split("=", 1); fg = feats(d)
        out[name] = {"kid": FI.kid(fr, fg), "fid": FI.fid(fr, fg), "prdc": FI.prdc(fr, fg)}
        print(a.key, name, round(out[name]["kid"]["kid_x1000"], 1), round(out[name]["fid"], 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump({a.key: out}, open(a.out, "w"), indent=1)
