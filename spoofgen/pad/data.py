"""Data of the TSTR protocol (Section IV-B; Supplementary "Experimental Setup Details").

Every image set is stored as `<name>.npy` (float16, N x 512 x 512, in [-1, 1], bright ridges, background -1, i.e.
the prepared image of the extractor mapped by 2 x - 1) with `<name>.json` = {"sources": [...], "subjects": [...]}.

  live_Training_{gb,cm}, live_Testing_{gb,cm}     LivDet2015 live captures (undecodable files are skipped)
  spoof_Testing_<sensor>_<material>               real testing spoofs of the eleven combinations
  real_Training_<code>                            real training spoofs of the seven combinations (ceiling arm)
  synth_<arm>_<code>                              spoof class of one arm: one image per selected live image

For domain m, N_m training live images of the same sensor are selected, N_m being the number of real training spoofs
of m (250 per GreenBit material; 494, 498 and 481 for CrossMatch body double, ecoflex and Play-Doh). The selection is
fixed (`select_sources`, seed 20261003) and shared by every arm: our generators render them, the retrained baseline
translates them, and the floor uses them unchanged.
"""
from __future__ import annotations

import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from .. import extractor as E

SENSORS = {"GreenBit": "gb", "CrossMatch": "cm"}
MATERIAL_NAMES = {"Ecoflex 00-50": "ecoflex", "Gelatine": "gelatin", "Latex": "latex", "WoodGlue": "woodglue",
                  "Liquid Ecoflex": "liquid_ecoflex", "RTV": "rtv", "Body Double": "bodydouble", "Ecoflex": "ecoflex",
                  "Playdoh": "playdoh", "Gelatin": "gelatin", "OOMOO": "oomoo"}
SOURCE_SEED = 20261003


def subject_of(path: str) -> str:
    """LivDet2015 file names start with the subject identifier."""
    return os.path.basename(path).split("_")[0]


def prepare_capture(path: str, ppi: float = 500.0):
    """8-bit capture -> prepared image in [-1, 1] (float16), or None if the file cannot be decoded."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    return (np.clip(E.prepare(E.to_signal(im), ppi).x_hat, 0, 1) * 2 - 1).astype(np.float16)


def write_set(out_dir: str, name: str, images, sources: list[str], subjects: list[str] | None = None, **extra):
    os.makedirs(out_dir, exist_ok=True)
    np.save(f"{out_dir}/{name}.npy", np.stack(images).astype(np.float16))
    json.dump({"sources": list(sources), "subjects": subjects or [subject_of(p) for p in sources], **extra},
              open(f"{out_dir}/{name}.json", "w"))


def load_set(out_dir: str, name: str):
    return np.load(f"{out_dir}/{name}.npy", mmap_mode="r"), json.load(open(f"{out_dir}/{name}.json"))


def _write_captures(out_dir, name, paths, workers=10, ppi: float = 500.0):
    from functools import partial
    with Pool(workers) as pl:
        arrs = pl.map(partial(prepare_capture, ppi=ppi), paths)
    keep = [(p, a) for p, a in zip(paths, arrs) if a is not None]
    write_set(out_dir, name, [a for _, a in keep], [p for p, _ in keep],
              skipped=[p for p, a in zip(paths, arrs) if a is None])


def build_livdet2015_sets(livdet_root: str, out_dir: str) -> None:
    """Live sets of both splits and the real testing spoofs of both sensors."""
    for split in ("Training", "Testing"):
        for sen, s in SENSORS.items():
            _write_captures(out_dir, f"live_{split}_{s}", sorted(glob.glob(f"{livdet_root}/{split}/{sen}/Live/*")))
    for sen, s in SENSORS.items():
        for d in sorted(glob.glob(f"{livdet_root}/Testing/{sen}/Fake/*")):
            _write_captures(out_dir, f"spoof_Testing_{s}_{MATERIAL_NAMES[os.path.basename(d)]}", sorted(glob.glob(f"{d}/*")))


def select_sources(b_dir: str, materials: list[str], counts: dict[str, int], seed: int = SOURCE_SEED) -> dict:
    """Training live images (paths of their B files) rendered for each domain, drawn without replacement."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in materials:
        sen = "GreenBit" if m.startswith("gb_") else "CrossMatch"
        files = sorted(glob.glob(f"{b_dir}/Training/LivDet2015_{sen}/*.npz"))
        n = counts[m]
        out[m] = [files[i] for i in rng.choice(len(files), n, replace=n > len(files))]
    return out


def quantize_8bit(x) -> np.ndarray:
    """Synthetic image in [-1, 1] -> the 8-bit grid of real captures: round((x + 1) 127.5) / 127.5 - 1."""
    x = np.clip(np.asarray(x, np.float32), -1, 1)
    return (np.round((x + 1) * 127.5) / 127.5 - 1).astype(np.float16)


def render_set(ckpt: str, sources: list, material: str, device: str = "cuda", input_dir: str | None = None,
               ppi: float = 500.0, kind: str = "b"):
    """Spoofs of one domain rendered by one generator checkpoint, one per source, noise fixed by finger and material.
    A source is a path or a pair [noise key, path]; the noise key defaults to the file stem (LivDet2015 image name,
    MH_<k> of a model-built identity) and is the finger name for FVC/SFinGe sources (e.g. FVC2004DB1_A_17_1).
    A path is a B file (.npz) or a capture, which is then prepared and encoded as the input `kind` of
    `spoofgen.sources.generator_input` (values rounded to float16) at resolution `ppi`."""
    import torch
    from ..generator import load_generator, noise_seed, render
    G, ck = load_generator(ckpt, device)
    mid = ck["materials"].index(material)
    out = []
    for src in sources:
        key, path = (src[0], src[1]) if isinstance(src, (list, tuple)) else (os.path.splitext(os.path.basename(src))[0], src)
        if input_dir:                                     # one-channel input variants of LivDet2015 images
            parts = path.split("/")
            x = np.load(f"{input_dir}/{parts[-3]}/{parts[-2]}/{os.path.splitext(parts[-1])[0]}.npy").astype(np.float32)
            x = x[None] if x.ndim == 2 else x
        elif path.endswith(".npz"):
            x = np.load(path)["B"].astype(np.float32)
        else:
            from ..sources import encode_capture
            x = encode_capture(path, kind, ppi)
        t = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)
        o = render(G, t, torch.tensor([mid], device=device), [noise_seed(key, material)])
        out.append(o[0, 0].cpu().numpy().astype(np.float16))
    return out
