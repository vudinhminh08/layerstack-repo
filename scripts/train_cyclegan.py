"""Retrained baseline of Abbas et al.: prepare the unpaired training domains of one material and train the official
CycleGAN (junyanz/pytorch-CycleGAN-and-pix2pix, commit 2a7afba) with the reported settings (`spoofgen.baselines`).

  python scripts/train_cyclegan.py --livdet2015 <root> --code gb_latex --cyclegan-root <repo> --out runs/cyclegan
  [--live-list selected_live.json]   (the paper's live selection; default: the SHA-256 order rule)
"""
import argparse
import json
import os
import random
import runpy
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import baselines as BL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--livdet2015", required=True); ap.add_argument("--code", required=True)
    ap.add_argument("--cyclegan-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--live-list", default="", help="JSON list of the live images to use (overrides the selection rule)")
    a = ap.parse_args()
    live, spoof = BL.training_domains(a.livdet2015, a.code)
    if a.live_list:
        live = [p for p in map(str, json.load(open(a.live_list)))]
    data = f"{a.out}/{a.code}/data"
    from PIL import Image
    for dom, paths in (("trainA", live), ("trainB", spoof)):
        os.makedirs(f"{data}/{dom}", exist_ok=True)
        for i, p in enumerate(paths):
            rgb, _ = BL.center_crop_resize(np.asarray(Image.open(p).convert("L")))
            Image.fromarray(rgb).save(f"{data}/{dom}/{i:06d}__{os.path.splitext(os.path.basename(str(p)))[0]}.png")
    import torch
    random.seed(BL.SEED); np.random.seed(BL.SEED); torch.manual_seed(BL.SEED); torch.cuda.manual_seed_all(BL.SEED)
    os.environ["PYTHONHASHSEED"] = str(BL.SEED)
    sys.argv = [f"{a.cyclegan_root}/train.py", "--dataroot", data, "--name", a.code, "--checkpoints_dir", f"{a.out}/checkpoints",
                *BL.TRAIN_FLAGS]
    sys.path.insert(0, a.cyclegan_root); os.chdir(a.cyclegan_root)
    runpy.run_path("train.py", run_name="__main__")


if __name__ == "__main__":
    main()
