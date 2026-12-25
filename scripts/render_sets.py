"""Render the synthetic spoof class of one arm for TSTR: one spoof per selected source of each training domain.

  python scripts/render_sets.py --pad <pad dir> --ckpt <generator checkpoint> --arm ours_g1 [--input-dir <dir>]
  python scripts/render_sets.py --pad <pad dir> --sources <pad dir>/sources_dp.json --ckpt <dp generator> --arm ours_g1

--sources (default <pad>/sources.json) maps each code to its sources (B files, captures, or [noise key, capture] pairs
written by scripts/source_sets.py); every code must be a material of the checkpoint (Digital Persona and Hi Scan: one
sources file and one generator per sensor).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.pad import data as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pad", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--input-dir", default="", help="one-channel input of an input variant (image, binary map)")
    ap.add_argument("--sources", default="", help="JSON {code: [source files]} (default: <pad>/sources.json)")
    ap.add_argument("--ppi", type=float, default=500.0, help="resolution of capture sources (B files need none)")
    ap.add_argument("--input-kind", default="b", choices=["b", "image", "image_mask", "binary"],
                    help="input encoded from capture sources (image + mask arm: image_mask with the image-input generator)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sources = json.load(open(a.sources or f"{a.pad}/sources.json"))
    for m, src in sources.items():
        imgs = P.render_set(a.ckpt, src, m, a.device, a.input_dir or None, ppi=a.ppi, kind=a.input_kind)
        paths = [x[1] if isinstance(x, (list, tuple)) else x for x in src]
        keys = [x[0] if isinstance(x, (list, tuple)) else os.path.splitext(os.path.basename(x))[0] for x in src]
        named = any(isinstance(x, (list, tuple)) for x in src)
        P.write_set(a.pad, f"synth_{a.arm}_{m}", imgs, paths, subjects=keys if named else None, ckpt=a.ckpt)
        print(a.arm, m, len(imgs), flush=True)


if __name__ == "__main__":
    main()
