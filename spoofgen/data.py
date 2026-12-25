"""Training data for G: B of the training live images and pools of real training spoofs per combination.

Layout of a B directory (written by scripts/build_b.py):
  <b_dir>/vocab.json                              {"materials": [...]}
  <b_dir>/Training/<sensor>/<image>.npz           B (4 x 512 x 512, float16), support (bool)
  <b_dir>/spoof_cache_Training/index.json         materials present
  <b_dir>/spoof_cache_Training/<material>.npy     real training spoofs, prepared like the live images, in [-1, 1]

Each item returns the generator input, its support, the reference ridge image mapped to [-1, 1], and a code m
drawn uniformly among the combinations of the same sensor. The generator input is B (4 channels) or, for the
input variants of Section IV-C, one channel read from `input_dir` (`<input_dir>/<split>/<sensor>/<image>.npy`):
the prepared live image (image input), the prepared live image multiplied by the support (image + mask) or the
binary ridge map (binary map). The structural loss always uses the ridge image decoded from B. The real spoof shown to D is drawn at random from the pool of m, unpaired
with the live input.
"""
from __future__ import annotations

import glob
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .extractor import ridge_image


def load_vocab(b_dir: str) -> list[str]:
    return sorted(json.load(open(f"{b_dir}/vocab.json"))["materials"])


SENSOR_TAGS = {"GreenBit": "gb", "CrossMatch": "cm", "Digital_Persona": "dp", "Hi_Scan": "hs"}


def sensor_of(path: str) -> str | None:
    """Sensor tag from the sensor directory (LivDet2015_<sensor>)."""
    return next((t for name, t in SENSOR_TAGS.items() if f"LivDet2015_{name}" in path), None)


def same_sensor_codes(path: str, materials: list[str]) -> list[str]:
    s = sensor_of(path)
    return [m for m in materials if m.startswith(f"{s}_")]


class SpoofPool:
    """Real training spoofs per combination, held in memory."""

    def __init__(self, b_dir: str, split: str, materials: list[str]):
        d = f"{b_dir}/spoof_cache_{split}"
        idx = json.load(open(f"{d}/index.json"))
        self.arr = {m: np.load(f"{d}/{m}.npy") for m in idx if m in materials}
        self.by_mat = {m: list(range(a.shape[0])) for m, a in self.arr.items()}
        self.materials = [m for m in materials if m in self.arr]

    def sample_batch(self, mats: list[str]) -> torch.Tensor:
        out = []
        for m in mats:
            a = self.arr[m]
            out.append(a[random.randrange(a.shape[0])].astype(np.float32))
        return torch.from_numpy(np.stack(out)[:, None])


class LiveBDataset(Dataset):
    def __init__(self, b_dir: str, split: str, materials: list[str], input_dir: str | None = None):
        sensors = {m.split("_")[0] for m in materials}
        self.files = [f for f in sorted(glob.glob(f"{b_dir}/{split}/*/*.npz")) if sensor_of(f) in sensors]
        if not self.files:
            raise RuntimeError(f"no npz in {b_dir}/{split}")
        self.materials = materials
        self.m2i = {m: i for i, m in enumerate(materials)}
        self.input_dir = input_dir

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        d = np.load(self.files[i], allow_pickle=True)
        B = d["B"].astype(np.float32)
        if B.shape[0] != 4:
            raise ValueError(f"{self.files[i]}: B must have 4 channels, got {B.shape[0]}")
        sup = d["support"].astype(np.float32)[None]
        ridge = ridge_image(B).astype(np.float32)[None] * 2.0 - 1.0
        if self.input_dir:
            parts = self.files[i].split("/")
            x = np.load(f"{self.input_dir}/{parts[-3]}/{parts[-2]}/{parts[-1][:-4]}.npy").astype(np.float32)
            x = x[None] if x.ndim == 2 else x                     # one channel stored as (H, W) or (1, H, W)
        else:
            x = B
        mat = random.choice(same_sensor_codes(self.files[i], self.materials))
        return torch.from_numpy(x), torch.from_numpy(sup), torch.from_numpy(ridge), self.m2i[mat], mat


def collate(batch):
    B = torch.stack([b[0] for b in batch])
    sup = torch.stack([b[1] for b in batch])
    ridge = torch.stack([b[2] for b in batch])
    mid = torch.tensor([b[3] for b in batch], dtype=torch.long)
    return B, sup, ridge, mid, [b[4] for b in batch]
