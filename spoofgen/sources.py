"""Finger sources rendered by the frozen generators (Section III-E) and the generator inputs of each arm.

Sources
- LivDet2015 training live images (main experiments).
- FVC2004 DB1_A (CrossMatch V300, optical), DB2_A (Digital Persona U.are.U 4000, optical) and DB3_A (Atmel
  FingerChip, thermal sweeping): first impression of fingers 1-100.
- SFinGe: first impression of fingers 1-100 of FVC2002 DB4_A and FVC2004 DB4_A.
- Identities built from a model (`model_identities`).
Every capture is prepared at 500 ppi and encoded by the same extractor. The resolution assumed when a capture is read is
an argument: for the TSTR source experiments (Tables tab:sources, S-tab:source_sensor, S-tab:source_contrast,
S-tab:sensor_signature, S-tab:binary_map) every FVC image, including the 512 ppi DB3_A, was read as 500 ppi
(PAD_PPI); for the identity experiment of Table S-tab:source_identity, DB3_A was read at its native 512 ppi
(IDENTITY_PPI). Each source finger is rendered once per material code and generator seed, with noise fixed by the
finger and the material (the finger name is the noise key, e.g. FVC2004DB1_A_17_1).

Generator inputs (one per arm; all values rounded to float16 as stored)
- "b":          B (4 channels).
- "image":      the prepared image x_hat (image-input variant).
- "image_mask": x_hat multiplied by the support (image + mask arm): the image-input generators, trained on the
                unmasked prepared images, render the masked image, so that they receive the same finger region as ours.
- "binary":     binary ridge map of SpoofGAN (MINDTCT -b of NBIS 5.0.0 on x_hat, ridges = 1) multiplied by the support.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import cv2
import numpy as np

from . import extractor as E

FVC2004_DBS = ("DB1_A", "DB2_A", "DB3_A")
PAD_PPI = {"DB1_A": 500.0, "DB2_A": 500.0, "DB3_A": 500.0, "DB4_A": 500.0}
IDENTITY_PPI = {"DB1_A": 500.0, "DB2_A": 500.0, "DB3_A": 512.0, "DB4_A": 500.0}
INPUTS = ("b", "image", "image_mask", "binary")


def fvc_first_impressions(root: str, edition: str, db: str, n: int = 100) -> list[tuple[str, str]]:
    """(finger name, path) of the first impression of fingers 1..n; root/<edition>/Dbs/<db>/<k>_1.tif."""
    return [(f"{edition}{db}_{k}_1", f"{root}/{edition}/Dbs/{db}/{k}_1.tif") for k in range(1, n + 1)]


def binary_ridge_map(x_hat: np.ndarray, support: np.ndarray, nbis_bin: str | None = None) -> np.ndarray:
    """SpoofGAN-style binary ridge map: MINDTCT -b on the prepared image (dark ridges, 8 bit, 500 ppi), ridges = 1,
    multiplied by the support (> 0.5)."""
    nb = nbis_bin or os.environ["NBIS_BIN"]
    x = np.clip(np.asarray(x_hat, np.float32), 0, 1); h, w = x.shape
    u = (255 * (1 - x)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as t:
        open(f"{t}/a.raw", "wb").write(u.tobytes())
        subprocess.run([f"{nb}/cjpegl", "jpl", f"{t}/a.raw", "-raw_in", f"{w},{h},8,500"], check=True, capture_output=True)
        subprocess.run([f"{nb}/mindtct", "-b", f"{t}/a.jpl", f"{t}/a"], check=True, capture_output=True)
        b = np.fromfile(f"{t}/a.brw", np.uint8).reshape(h, w)
    return ((b == 0) & (np.asarray(support) > 0.5)).astype(np.float16)


def generator_input(kind: str, x_hat: np.ndarray, support: np.ndarray, ppi: float = 500.0) -> np.ndarray:
    """Input array (C x 512 x 512, float32 holding float16 values) of one arm for a prepared image."""
    if kind == "b":
        return E.extract_b(x_hat, support, ppi).astype(np.float16).astype(np.float32)
    if kind == "image":
        return np.asarray(x_hat, np.float32).astype(np.float16).astype(np.float32)[None]
    if kind == "image_mask":
        return (np.asarray(x_hat, np.float32) * (np.asarray(support) > 0.5)).astype(np.float16).astype(np.float32)[None]
    if kind == "binary":
        return binary_ridge_map(x_hat, support).astype(np.float32)[None]
    raise ValueError(f"unknown input {kind!r}")


def encode_capture(path: str, kind: str = "b", ppi: float = 500.0) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"cannot read {path}")
    prep = E.prepare(E.to_signal(im), ppi)
    return generator_input(kind, prep.x_hat, prep.support, E.TARGET_PPI)
