"""Train one detector of the TSTR protocol and score the LivDet2015 testing sets.

  python -m spoofgen.pad.train --data <pad dir> --arm ours_g1 --seed 1 --out runs/ours_g1/s1        (synthetic)
  python -m spoofgen.pad.train --data <pad dir> --arm real --seed 1 --out runs/ceiling/s1          (ceiling)
  python -m spoofgen.pad.train --data <pad dir> --arm live --seed 1 --out runs/floor/s1            (floor)
  python -m spoofgen.pad.train --data <pad dir> --arm real --real-fraction 0.1 --seed 1 ...        (10 % real spoofs)
  python -m spoofgen.pad.train --data <pad dir> --arm ours_g1 --with-real --real-fraction 0.1 ...  (10 % real + ours)

Spoof class: the synthetic sets `synth_<arm>_<code>` of the seven training domains (or `real_Training_<code>` for
--arm real). With --with-real, the spoof class has fourteen sources: the (fixed subsets of the) real training spoofs of
the seven domains first, then the seven synthetic sets; a source is drawn uniformly and then an image. Synthetic images
are quantized to 8 bits. Bona fide class: the training live sets of both sensors. Each step builds a balanced batch of 64: each
bona fide sample draws a sensor uniformly and then an image; each spoof sample draws a domain uniformly and then an
image. Augmentation: horizontal flip (p = 0.5), rotation up to +-20 degrees and shear up to +-0.2 degrees on the
512 x 512 frame, which is then resized to 224 x 224 (testing: resizing only). Adam (lr 1e-4, weight decay 4e-4),
3,000 steps, 5 % linear warm-up and cosine decay. Deterministic: the same seed on the same GPU model reproduces every
prediction. Output: predictions.csv (one row per testing image, plus live validation images `live_Validation_<sensor>`
when present, as material "val_live") and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as P
from .models import build_detector, hinge

TRAIN_CODES = ("cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def to_detector_input(x: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) in [-1, 1], bright ridges -> dark ridges on white in [0, 1], 224 x 224, 3 channels, ImageNet norm."""
    y = 1.0 - (x.clamp(-1, 1) + 1.0) / 2.0
    y = F.interpolate(y, size=(224, 224), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1).repeat(1, 3, 1, 1)
    return (y - torch.tensor(MEAN, device=y.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=y.device).view(1, 3, 1, 1)


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Horizontal flip, rotation in [-20, 20] degrees, shear in [-0.2, 0.2] degrees; the background stays at -1."""
    b = x.shape[0]
    flip = (torch.rand(b, generator=g) < 0.5).float() * -2 + 1
    ang = (torch.rand(b, generator=g) * 2 - 1) * math.radians(20)
    sh = torch.tan((torch.rand(b, generator=g) * 2 - 1) * math.radians(0.2))
    c, s = ang.cos(), ang.sin()
    th = torch.stack([torch.stack([c * flip, (-s + c * sh), torch.zeros(b)], 1),
                      torch.stack([s * flip, (c + s * sh), torch.zeros(b)], 1)], 1)
    grid = F.affine_grid(th.to(x.device), x.shape, align_corners=False)
    return (F.grid_sample(x + 1, grid, align_corners=False, padding_mode="zeros") - 1).clamp(-1, 1)


def learning_rate(step: int, total: int, lr: float, lr_min: float, warm: int) -> float:
    if step <= warm:
        return lr * step / max(warm, 1)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))


def real_subset(n: int, fraction: float, seed: int, key: str) -> np.ndarray:
    """Fixed subset of n real spoofs (scarce real spoofs): a fraction 1 keeps all; otherwise max(1, round(n f)) images
    drawn from a permutation keyed by (material, seed), so a smaller subset is contained in a larger one."""
    if fraction >= 1.0:
        return np.arange(n)
    h = int(hashlib.sha256(f"{key}|{seed}".encode()).hexdigest(), 16) % (2 ** 32)
    return np.sort(np.random.default_rng(h).permutation(n)[: max(1, int(round(n * fraction)))])


def score(C, data_dir: str, device, out: str) -> list:
    C.eval()
    rows = []
    names = (sorted(glob.glob(f"{data_dir}/live_Testing_*.npy")) + sorted(glob.glob(f"{data_dir}/spoof_Testing_*.npy"))
             + sorted(glob.glob(f"{data_dir}/live_Validation_*.npy")))
    for f in names:
        name = os.path.basename(f)[:-4]
        arr, meta = P.load_set(data_dir, name)
        sensor = name.split("_")[2]
        material = ("val_live" if name.startswith("live_Validation") else "live" if name.startswith("live")
                    else f"{sensor}_{'_'.join(name.split('_')[3:])}")
        for s in range(0, len(arr), 64):
            with torch.no_grad():
                lg = C(to_detector_input(torch.from_numpy(np.asarray(arr[s:s + 64], np.float32))[:, None].to(device)))[:, 0]
            for i, (p, l) in enumerate(zip(torch.sigmoid(lg).cpu().numpy(), lg.cpu().numpy())):
                rows.append((sensor, material, int(material not in ("live", "val_live")), meta["subjects"][s + i],
                             os.path.basename(meta["sources"][s + i]), float(p), float(l)))
    with open(f"{out}/predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sensor", "material", "is_spoof", "subject", "image", "p_spoof", "logit"])
        w.writerows(rows)
    return rows


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of the image sets")
    ap.add_argument("--arm", required=True, help="synthetic arm name, 'real' (ceiling) or 'live' (floor)")
    ap.add_argument("--codes", default=",".join(TRAIN_CODES), help="training domains of the spoof class")
    ap.add_argument("--live-sets", default="gb,cm", help="sensor tags of the bona fide sets live_Training_<tag>")
    ap.add_argument("--no-quantize", dest="quantize", action="store_false",
                    help="do not quantize synthetic images to 8 bits (every synthetic arm of the paper is quantized)")
    ap.add_argument("--real-fraction", type=float, default=1.0, help="scarce real spoofs: fraction kept per domain")
    ap.add_argument("--with-real", action="store_true", help="add the real training spoofs (after --real-fraction) to a synthetic arm")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--backbone", default="mosfpad", choices=["mosfpad", "resnet50"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=4e-4)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None) -> None:
    a = make_parser().parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    live = [P.load_set(a.data, f"live_Training_{s}") for s in a.live_sets.split(",") if s]
    codes = [c for c in a.codes.split(",") if c]
    sources = ([("real", m) for m in codes] if a.arm == "real" or a.with_real else []) + \
              ([("synth", m) for m in codes] if a.arm != "real" else [])
    spoof, quant, idx = [], [], []
    for kind, m in sources:
        if kind == "real":
            name = f"real_Training_{m}" if os.path.exists(f"{a.data}/real_Training_{m}.npy") else f"spoof_Training_{m}"
            arr, _ = P.load_set(a.data, name)
            ix = real_subset(len(arr), a.real_fraction, a.subset_seed, m)
        else:
            arr, _ = P.load_set(a.data, f"synth_{a.arm}_{m}")
            ix = np.arange(len(arr))
        spoof.append(arr); quant.append(kind == "synth" and a.quantize); idx.append(ix)
    C = build_detector(a.backbone, pretrained=True).to(dev)
    opt = torch.optim.Adam(C.parameters(), a.lr, weight_decay=a.wd)
    g = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    h = a.batch // 2
    warm = max(1, a.steps // 20)
    for step in range(1, a.steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = learning_rate(step, a.steps, a.lr, a.lr * 0.1, warm)
        xs = []
        for _ in range(h):                                     # bona fide: sensor uniformly, then an image
            k = rng.integers(len(live)); arr, _ = live[k]
            ix = np.arange(len(arr))
            xs.append(np.asarray(arr[ix[rng.integers(len(ix))]], np.float32))
        for _ in range(h):                                     # spoof: domain uniformly, then an image
            k = rng.integers(len(spoof))
            x = np.asarray(spoof[k][idx[k][rng.integers(len(idx[k]))]], np.float32)
            xs.append(P.quantize_8bit(x) if quant[k] else x)
        xb = to_detector_input(augment(torch.from_numpy(np.stack(xs))[:, None].to(dev), g))
        yb = torch.tensor([0] * h + [1] * h, device=dev)
        C.train()
        loss = hinge(C(xb)[:, 0], yb)
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"  {step}  loss={loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    score(C, a.data, dev, a.out)
    json.dump({"args": vars(a), "minutes": round((time.time() - t0) / 60, 1)}, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
