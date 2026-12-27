"""Fidelity of synthetic spoof sets to real spoofs (inputs of tab_fidelity.py and tab_binary_map.py).

  python scripts/fidelity_cells.py --real sets/spoof_Testing_gb_latex.npy --arm ours_g1=sets_g1/synth_ours_gb_latex.npy \\
      --arm ours_g2=... --key gb_latex --png-dir tmp/fid --out cells/gb_latex.json [--weights <inception weights>]

Each set is a rendered set (`<name>.npy` of `spoofgen.pad.data`: the real testing spoofs and, per arm, the spoof class
of its TSTR training set) or a directory of PNG images. A rendered set is first written as 8-bit PNGs in set order
(`spoofgen.fidelity.export_set_pngs`: round(clip((1 - x) 127.5)), dark ridges) under --png-dir, as in the paper.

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
    ap.add_argument("--png-dir", default="fidelity_png", help="where rendered sets are written as PNG")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def feats(src, name):
        paths = (FI.export_set_pngs(src, f"{a.png_dir}/{a.key}/{name}") if src.endswith(".npy")
                 else sorted(glob.glob(f"{src}/*.png")))
        return FI.inception_features(paths, device=a.device, weights_path=a.weights)

    fr = feats(a.real, "real"); out = {}
    for spec in a.arm:
        name, d = spec.split("=", 1); fg = feats(d, name)
        out[name] = {"kid": FI.kid(fr, fg), "fid": FI.fid(fr, fg), "prdc": FI.prdc(fr, fg)}
        print(a.key, name, round(out[name]["kid"]["kid_x1000"], 1), round(out[name]["fid"], 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump({a.key: out}, open(a.out, "w"), indent=1)
