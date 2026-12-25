"""Baseline of Abbas et al. (IET Biometrics, 2026): one CycleGAN per material (Section IV-B; Supplementary "Compared
Baselines").

- Released weights: the authors' checkpoints (trained on CrossMatch images of LivDet 2009, 2013 and 2015).
- Retrained baseline: one CycleGAN per material on the LivDet2015 training split with the official implementation
  (junyanz/pytorch-CycleGAN-and-pix2pix, commit 2a7afba) and the settings Abbas et al. report: nine-block ResNet
  generator, basic PatchGAN discriminator, instance norm, no dropout, least-squares adversarial loss, cycle weights 10
  and identity weight 0.5, 100 epochs at a constant and 100 at a linearly decaying learning rate (Adam 2e-4,
  beta1 0.5), pool 50, images center-cropped to a square and resized to 512 x 512 (bicubic, RGB), equal numbers of
  live and spoof images (all spoofs of the material and as many live images, in a stable SHA-256 order), random
  horizontal flips. Batch size 1 instead of 2 to fit GPU memory; seed 20261016; the final checkpoint is used.

Translation for TSTR: each selected training live image (the same sources our generator renders) is center-cropped
and resized as above, translated by G_A, converted to gray (0.299 R + 0.587 G + 0.114 B), resized back into the
crop region of the original frame (white background) and prepared like every capture (500 ppi, 512 x 512 frame).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

COHORTS = {  # code -> (sensor, LivDet2015 directory)
    "gb_ecoflex": ("GreenBit", "Ecoflex 00-50"), "gb_gelatin": ("GreenBit", "Gelatine"), "gb_latex": ("GreenBit", "Latex"),
    "gb_woodglue": ("GreenBit", "WoodGlue"), "cm_bodydouble": ("CrossMatch", "Body Double"),
    "cm_ecoflex": ("CrossMatch", "Ecoflex"), "cm_playdoh": ("CrossMatch", "Playdoh"),
}
COHORT_ID = {"gb_gelatin": "gb_gelatine"}           # identifier used in the hash key of the live selection
SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
TRAIN_FLAGS = ["--model", "cycle_gan", "--batch_size", "1", "--load_size", "512", "--crop_size", "512",
               "--preprocess", "none", "--input_nc", "3", "--output_nc", "3", "--netG", "resnet_9blocks",
               "--netD", "basic", "--norm", "instance", "--no_dropout", "--gan_mode", "lsgan",
               "--lambda_A", "10.0", "--lambda_B", "10.0", "--lambda_identity", "0.5",
               "--n_epochs", "100", "--n_epochs_decay", "100", "--epoch_count", "1", "--lr", "0.0002", "--beta1", "0.5",
               "--lr_policy", "linear", "--pool_size", "50", "--num_threads", "4", "--no_html", "--save_epoch_freq", "200"]
SEED = 20261016


def _images(d: Path) -> list[Path]:
    return sorted((p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES), key=lambda p: p.name)


def training_domains(livdet2015_root: str, code: str) -> tuple[list[Path], list[Path]]:
    """(live, spoof) training images of one material: all spoofs and as many live images, chosen in the order of
    sha256("<cohort>:live\\0<path>"). The key contains the path string, so the selection depends on where the dataset
    is stored; the lists used for the paper are part of the split lists available on request."""
    sensor, directory = COHORTS[code]
    root = Path(livdet2015_root)
    live = _images(root / "Training" / sensor / "Live")
    spoof = _images(root / "Training" / sensor / "Fake" / directory)
    cid = COHORT_ID.get(code, code)
    key = lambda p: hashlib.sha256(f"{cid}:live\0{p.as_posix()}".encode("utf-8")).hexdigest()  # noqa: E731
    sel = sorted(live, key=key)[:len(spoof)]
    return sorted(sel, key=lambda p: p.as_posix()), sorted(spoof, key=lambda p: p.as_posix())


def center_crop_resize(gray_u8: np.ndarray, size: int = 512):
    """Square center crop and bicubic resize (RGB uint8), with the crop box (top, left, side)."""
    from PIL import Image
    h, w = gray_u8.shape; s = min(h, w); left, top = (w - s) // 2, (h - s) // 2
    im = Image.fromarray(np.asarray(gray_u8, np.uint8)).convert("RGB").crop((left, top, left + s, top + s))
    return np.asarray(im.resize((size, size), resample=Image.Resampling.BICUBIC), np.uint8), (top, left, s)


def back_to_frame(gray_u8: np.ndarray, shape, box) -> np.ndarray:
    """Translated crop -> original image size: bicubic resize to the crop side, placed in the crop box, white elsewhere."""
    from PIL import Image
    top, left, s = box; out = np.full(tuple(shape), 255, np.uint8)
    out[top:top + s, left:left + s] = np.asarray(Image.fromarray(np.asarray(gray_u8, np.uint8)).resize((s, s), resample=Image.Resampling.BICUBIC), np.uint8)
    return out


def load_generator_a(cyclegan_root: str, weights: str):
    import sys
    import torch
    sys.path.insert(0, cyclegan_root)
    from models import networks
    g = networks.define_G(3, 3, 64, "resnet_9blocks", "instance", False, "normal", 0.02).eval()
    g.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()}, strict=True)
    return g


def translate(g, gray_u8: np.ndarray) -> np.ndarray:
    """Capture (uint8, original size, dark ridges) -> translated spoof prepared in [-1, 1] (float16)."""
    import torch
    from . import extractor as E
    rgb, box = center_crop_resize(gray_u8)
    with torch.no_grad():
        o = g(torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1))[0].numpy()
    rgbo = np.clip((o + 1) * 127.5, 0, 255)
    gray = np.clip(0.299 * rgbo[0] + 0.587 * rgbo[1] + 0.114 * rgbo[2], 0, 255).astype(np.uint8)
    full = back_to_frame(gray, gray_u8.shape, box)
    frame = np.clip(E.prepare(E.to_signal(full), 500.0).x_hat * 255, 0, 255).astype(np.uint8)
    return (frame.astype(np.float32) / 127.5 - 1).astype(np.float16)
