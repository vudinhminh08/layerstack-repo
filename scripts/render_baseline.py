"""Render the synthetic spoof class of a baseline arm (Abbas et al., retrained or released weights) for TSTR: the
CycleGAN G_A of each code translates the same sources our generators render (`spoofgen.baselines.translate`).

  python scripts/render_baseline.py --pad data/pad --arm abbas_retrained --livdet2015 <root> --cyclegan-root <repo> \
      --checkpoints runs/cyclegan/checkpoints
  python scripts/render_baseline.py --pad data/pad --arm abbas_released --livdet2015 <root> --cyclegan-root <repo> \
      --weights released_weights.json
  python scripts/render_baseline.py --pad data/pad13_resplit --arm abbas_retrained --cyclegan-root <repo> \
      --checkpoints runs/cyclegan/checkpoints            (LivDet2013: the sources are captures)

--checkpoints: the --out/checkpoints directory of scripts/train_cyclegan.py (<dir>/<code>/latest_net_G_A.pth);
--weights: JSON {code: G_A weights file}. A source that is a B file (.npz) is mapped back to its LivDet2015 training
live capture (<root>/Training/<sensor>/Live/<stem>.png or .bmp); any other source is read as a capture.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import baselines as BL  # noqa: E402
from spoofgen.pad import data as P  # noqa: E402

B_DIRS = {"LivDet2015_GreenBit": "GreenBit", "LivDet2015_CrossMatch": "CrossMatch"}


def capture_of(src: str, livdet2015: str) -> str:
    if not src.endswith(".npz"):
        return src
    sensor = B_DIRS[os.path.basename(os.path.dirname(src))]
    stem = os.path.splitext(os.path.basename(src))[0]
    for ext in (".png", ".bmp"):
        p = f"{livdet2015}/Training/{sensor}/Live/{stem}{ext}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no LivDet2015 capture for {src}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pad", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--sources", default="", help="JSON {code: [sources]} (default: <pad>/sources.json)")
    ap.add_argument("--livdet2015", default="", help="LivDet2015 root (needed when the sources are B files)")
    ap.add_argument("--cyclegan-root", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoints"); g.add_argument("--weights")
    a = ap.parse_args()
    import cv2
    sources = json.load(open(a.sources or f"{a.pad}/sources.json"))
    weights = json.load(open(a.weights)) if a.weights else \
        {c: f"{a.checkpoints}/{c}/latest_net_G_A.pth" for c in sources}
    for code, src in sources.items():
        if not os.path.exists(weights[code]):
            sys.exit(f"missing G_A weights for {code}: {weights[code]}")
        gen = BL.load_generator_a(os.path.abspath(a.cyclegan_root), weights[code])
        caps = [capture_of(s, a.livdet2015) for s in src]
        imgs = []
        for p in caps:
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if im is None:
                sys.exit(f"cannot read {p}")
            imgs.append(BL.translate(gen, im))
        P.write_set(a.pad, f"synth_{a.arm}_{code}", imgs, caps, weights=weights[code])
        print(a.arm, code, len(imgs), flush=True)


if __name__ == "__main__":
    main()
