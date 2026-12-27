"""Retrained baseline of Abbas et al.: prepare the unpaired training domains of one material and train the official
CycleGAN (junyanz/pytorch-CycleGAN-and-pix2pix, commit 2a7afba) with the reported settings (`spoofgen.baselines`).

  python scripts/train_cyclegan.py --livdet2015 <root> --code gb_latex --cyclegan-root <repo> --out runs/cyclegan \
      --live-list selected_live.json

--live-list is the paper's live selection (JSON list of file paths relative to the LivDet2015 root, part of the split
lists available on request) and is required. `--live-rule sha256` instead applies the SHA-256 order rule of
`spoofgen.baselines.training_domains` to the local paths; its key contains the path string, so it gives a cohort of
the same size but not the paper's, and is not a reproduction.
The prepared domains are recorded in <out>/<code>/data/manifest.json; a non-empty data directory prepared from
other images is refused. All paths are made absolute before the upstream script changes directory.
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
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--live-list", help="JSON list of the paper's live images (relative to the LivDet2015 root)")
    g.add_argument("--live-rule", choices=["sha256"], help="select live images locally (not the paper's cohort)")
    a = ap.parse_args()
    root, out, cg = (os.path.abspath(x) for x in (a.livdet2015, a.out, a.cyclegan_root))
    live, spoof = BL.training_domains(root, a.code)
    if a.live_list:
        live = [p if os.path.isabs(p) else os.path.join(root, p) for p in map(str, json.load(open(a.live_list)))]
        if len(live) != len(spoof):
            sys.exit(f"--live-list has {len(live)} images, the material has {len(spoof)} spoofs")
    live, spoof = [str(p) for p in live], [str(p) for p in spoof]
    data = f"{out}/{a.code}/data"
    manifest = {"code": a.code, "trainA": [os.path.relpath(p, root) for p in live],
                "trainB": [os.path.relpath(p, root) for p in spoof]}
    mpath = f"{data}/manifest.json"
    names = {dom: [f"{i:06d}__{os.path.splitext(os.path.basename(p))[0]}.png" for i, p in enumerate(paths)]
             for dom, paths in (("trainA", live), ("trainB", spoof))}
    if os.path.exists(mpath):
        if json.load(open(mpath)) != manifest:
            sys.exit(f"{data} was prepared from other images: use a new --out")
    elif any(os.listdir(f"{data}/{d}") for d in names if os.path.isdir(f"{data}/{d}")):
        sys.exit(f"{data} is not empty and has no manifest: use a new --out")
    from PIL import Image
    for dom, paths in (("trainA", live), ("trainB", spoof)):
        os.makedirs(f"{data}/{dom}", exist_ok=True)
        if sorted(os.listdir(f"{data}/{dom}")) == sorted(names[dom]):
            continue
        for p, n in zip(paths, names[dom]):
            rgb, _ = BL.center_crop_resize(np.asarray(Image.open(p).convert("L")))
            Image.fromarray(rgb).save(f"{data}/{dom}/{n}")
        if sorted(os.listdir(f"{data}/{dom}")) != sorted(names[dom]):
            sys.exit(f"{data}/{dom} holds files outside the manifest")
    json.dump(manifest, open(mpath, "w"), indent=1)
    import torch
    random.seed(BL.SEED); np.random.seed(BL.SEED); torch.manual_seed(BL.SEED); torch.cuda.manual_seed_all(BL.SEED)
    os.environ["PYTHONHASHSEED"] = str(BL.SEED)
    sys.argv = [f"{cg}/train.py", "--dataroot", data, "--name", a.code, "--checkpoints_dir", f"{out}/checkpoints",
                *BL.TRAIN_FLAGS]
    sys.path.insert(0, cg); os.chdir(cg)
    runpy.run_path("train.py", run_name="__main__")


if __name__ == "__main__":
    main()
