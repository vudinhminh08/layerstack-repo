"""Identity evaluation (Section IV-D; Supplementary Section S-VI).

Protocol of Table tab:identity_main:
- Query fingers: every LivDet2015 testing finger, represented by its lowest-index capture (`testing_fingers`).
- Each synthetic spoof rendered from that capture is matched with FLARE (Pan et al., 2025; VotingPose + FDD) against a
  different live capture of the same finger (`gallery_capture`: the next decodable capture).
- Thresholds at FMR 1 % and 0.1 % are set from impostor pairs of live captures of different fingers (the prepared
  live query image of each finger against the galleries of all other fingers), and kept fixed for every arm.
- TMR is the fraction of genuine scores above the threshold; intervals and paired differences resample subjects
  (2,000 resamples, ratio of per-subject sums).
- BOZORTH3 (NIST NBIS 5.0.0): minutiae from MINDTCT; each query is compared with its genuine gallery and 10 impostor
  galleries of other fingers drawn with a fixed seed; the threshold is the 99.9 % quantile of the impostor scores.

FLARE and NBIS are external tools; set FLARE_ROOT to the `infer_FLARE` directory of the FLARE release and NBIS_BIN to
the NBIS binaries.
"""
from __future__ import annotations

import csv
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

FMRS = (0.01, 0.001)
BOOT_SEED = 20261105


# ---------------------------------------------------------------- fingers and captures
def finger_key(stem: str) -> str:
    """LivDet2015 capture name <subject>_<finger>_<index> -> <subject>_<finger>."""
    return stem.rsplit("_", 1)[0]


def frgp(code: str) -> str:
    """Finger position code: GreenBit uses 0-9, CrossMatch L1-L5 / R1-R5 (left 1-5, right 6-10)."""
    n = int(code) if code.isdigit() else (0 if code[0] == "L" else 5) + int(code[1])
    return f"{n:02}"


def testing_fingers(b_testing_dir: str) -> list[str]:
    """One query per testing finger: the B file of its lowest-index capture."""
    by_finger = {}
    for p in sorted(glob.glob(f"{b_testing_dir}/*.npz")):
        st = Path(p).stem
        k, idx = st.rsplit("_", 1)
        i = int(idx) if idx.isdigit() else 10 ** 6
        if k not in by_finger or i < by_finger[k][0]:
            by_finger[k] = (i, p)
    return [p for _, p in sorted(by_finger.values(), key=lambda x: x[1])]


def gallery_capture(live_dir: str, stem: str):
    """Another live capture of the same finger: the lowest-index decodable capture other than `stem`."""
    from PIL import Image
    base, k0 = stem.rsplit("_", 1)
    cands = sorted((int(p.stem.rsplit("_", 1)[1]), p) for p in Path(live_dir).glob(base + "_*")
                   if p.stem.rsplit("_", 1)[0] == base and p.stem.rsplit("_", 1)[1] != k0 and p.stem.rsplit("_", 1)[1].isdigit())
    for _, p in cands:
        try:
            with Image.open(p) as im:
                im.convert("L").load()
            return p
        except Exception:
            continue
    return None


def save_png(x, path) -> None:
    """Image in [-1, 1] (bright ridges) -> 8-bit PNG with dark ridges, 500 dpi."""
    from PIL import Image
    u8 = ((np.asarray(x, np.float32) + 1) * 127.5).astype(np.uint8)
    Image.fromarray(255 - u8).save(path, dpi=(500, 500))


# ---------------------------------------------------------------- FLARE
def run_flare(pairs: list[tuple[str, str, str, str]], work_dir: str, gpu: str = "0") -> tuple[np.ndarray, list, list]:
    """Score queries against galleries with FLARE.

    pairs: (query image, gallery image, subject, finger position) for each finger. Images are linked into the FLARE
    naming convention S<subject>F<frgp>_<device>.png (query device GEN, gallery device LIVE). Returns the score matrix
    (queries x galleries) with the query and gallery names.
    """
    root = Path(os.environ["FLARE_ROOT"]).resolve()
    work = Path(work_dir).resolve()
    qd, gd = work / "image" / "query", work / "image" / "gallery"
    qd.mkdir(parents=True, exist_ok=True); gd.mkdir(parents=True, exist_ok=True)
    want = {d: {f"S{subj}F{int(fp):02d}_{dev}.png" for _, _, subj, fp in pairs} for d, dev in ((qd, "GEN"), (gd, "LIVE"))}
    for d, names in want.items():
        extra = sorted(set(os.listdir(d)) - names)
        if extra:
            raise ValueError(f"{d} holds {len(extra)} images outside this cohort (e.g. {extra[0]}); use an empty work directory")
    for q, g, subj, fp in pairs:
        for src, d, dev in ((q, qd, "GEN"), (g, gd, "LIVE")):
            t = d / f"S{subj}F{int(fp):02d}_{dev}.png"
            if t.is_symlink() and Path(os.readlink(t)) != Path(src).resolve():
                raise ValueError(f"{work} already links {t.name} to another image; use an empty work directory")
            if not t.is_symlink():
                os.symlink(Path(src).resolve(), t)
    py = sys.executable
    for cmd in (["extract_VotingPose.py", "-f", str(work), "-g", str(gpu)],
                ["extract_FDD.py", "-f", str(work), "-p", "VotingPose", "-g", str(gpu)]):
        p = subprocess.run([py, *cmd], cwd=root, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"FLARE {cmd[0]} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return load_score_matrix(work / "FDD_feat_VotingPose" / "score_FDD.csv")


def load_score_matrix(path):
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows, names = [], []
        for row in reader:
            names.append(row[0]); rows.append([float(x) for x in row[1:]])
    return np.array(rows), names, header[1:]


def split_scores(mat, query_names, gallery_names):
    """Genuine score of each query (its own finger's gallery) and all impostor scores."""
    owner = lambda n: Path(n).stem.split("_")[0]
    col = {owner(g): j for j, g in enumerate(gallery_names)}
    mat = np.asarray(mat, float)
    genuine, mask = {}, np.ones(mat.shape, bool)
    for i, q in enumerate(query_names):
        k = owner(q)
        if k not in col:
            raise ValueError(f"query {q} has no gallery")
        genuine[k] = float(mat[i, col[k]]); mask[i, col[k]] = False
    return genuine, mat[mask]


# ---------------------------------------------------------------- thresholds and rates
def threshold_at_fmr(impostor, fmr: float) -> float:
    """Smallest score above the k-th largest impostor score, k = floor(fmr N): at most a fraction fmr of impostor
    pairs reach it."""
    s = np.sort(np.asarray(impostor, float)); k = int(np.floor(fmr * len(s)))
    return float(np.nextafter(s[-k - 1], np.inf))


def subject_of_key(key: str) -> str:
    return re.match(r"S(.+)F", key).group(1)


def _boot(v, owner, reps, seed):
    u, inv = np.unique(owner, return_inverse=True)
    s = np.bincount(inv, v, len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
    pick = np.random.default_rng(seed).integers(len(u), size=(reps, len(u)))
    e = s[pick].sum(1) / c[pick].sum(1)
    return [float(np.quantile(e, .025)), float(np.quantile(e, .975))]


def rate(accepted, owner, reps: int = 2000, seed: int = BOOT_SEED):
    """Mean of 0/1 decisions with a 95 % interval resampling subjects."""
    a = np.asarray(accepted, float)
    return float(a.mean()), _boot(a, np.asarray(owner), reps, seed)


def paired_difference(a, b, owner, reps: int = 2000, seed: int = BOOT_SEED):
    """Mean of a - b over the same fingers with a 95 % interval resampling subjects."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), _boot(d, np.asarray(owner), reps, seed)


# ---------------------------------------------------------------- BOZORTH3
def nbis(tool: str) -> str:
    return str(Path(os.environ["NBIS_BIN"]) / tool)


def minutiae(image: str, out_root: str) -> str:
    """MINDTCT minutiae (.xyt): the 8-bit image is encoded losslessly (cjpegl, 500 ppi) and passed to mindtct."""
    from PIL import Image
    if os.path.exists(out_root + ".xyt"):
        return out_root + ".xyt"
    u8 = np.asarray(Image.open(image).convert("L"), np.uint8); h, w = u8.shape
    open(out_root + ".raw", "wb").write(u8.tobytes())
    subprocess.run([nbis("cjpegl"), "jpl", out_root + ".raw", "-raw_in", f"{w},{h},8,500"], check=True, capture_output=True)
    subprocess.run([nbis("mindtct"), out_root + ".jpl", out_root], check=True, capture_output=True)
    for e in (".raw", ".jpl", ".brw", ".dm", ".hcm", ".lcm", ".lfm", ".qm", ".min"):
        if os.path.exists(out_root + e):
            os.remove(out_root + e)
    return out_root + ".xyt"


def bozorth(probe_xyt: str, gallery_xyts: list[str]) -> list[float]:
    """BOZORTH3 scores of one probe against each gallery."""
    p = subprocess.run([nbis("bozorth3"), "-p", probe_xyt, *gallery_xyts], capture_output=True, text=True, check=True)
    return [float(x.split()[0]) for x in p.stdout.strip().splitlines()]


def bozorth_tmr(query_xyt: dict, gallery_xyt: dict, n_impostor: int = 10, seed: int = 20261204, q: float = 0.999):
    """Genuine score per finger and the impostor threshold (quantile q of scores against n_impostor galleries of
    other fingers drawn per query with a fixed seed). Keys are finger names <subject>_<finger>_<index>."""
    pool = sorted(gallery_xyt)
    rng = np.random.default_rng(seed)
    genuine, impostor = {}, []
    for st in sorted(query_xyt):
        others = [pool[i] for i in rng.choice(len(pool), n_impostor + 1, replace=False)
                  if pool[i].split("_")[:2] != st.split("_")[:2]][:n_impostor]
        sc = bozorth(query_xyt[st], [gallery_xyt[st]] + [gallery_xyt[k] for k in others])
        genuine[st] = sc[0]; impostor += sc[1:]
    return genuine, float(np.quantile(np.array(impostor), q, method="higher"))
