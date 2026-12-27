"""Classical matchers of Table S-tab:representation_identity: SourceAFIS 3.18.1 (default parameters) and BOZORTH3 of
NBIS 5.0.0 on MINDTCT minutiae, on the original images resampled to 500 ppi, scored on the same pairs as the reader.

SourceAFIS runs as its official Java library behind a line-oriented runner (tools/sourceafis; build it with
`mvn -q package` in that directory, which gives target/sourceafis-runner-1.0.jar). Extraction and matching are done
entirely by SourceAFIS; the score of a pair (i, j) is the match of probe i against gallery j. BOZORTH3 scores probe i
against gallery j with `bozorth3 -p <i> -G <gallery list>`. NBIS tools are read from $NBIS_BIN.

Resolution of each set (FVC documentation): 500 ppi, except FVC2002 DB2_A (569) and FVC2004 DB3_A (512). Images not
at 500 ppi are resized by 500/ppi (cv2.INTER_AREA when shrinking, cv2.INTER_CUBIC when enlarging).
"""
from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import threading
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .identity import minutiae, nbis

FVC_SETS = {"FVC2000_DB1_A": ("FVC2000", "Db1_a", 500.0), "FVC2000_DB2_A": ("FVC2000", "Db2_a", 500.0),
            "FVC2000_DB3_A": ("FVC2000", "Db3_a", 500.0), "FVC2002_DB1_A": ("FVC2002", "Db1_a", 500.0),
            "FVC2002_DB2_A": ("FVC2002", "Db2_a", 569.0), "FVC2004_DB2_A": ("FVC2004", "DB2_A", 500.0),
            "FVC2004_DB3_A": ("FVC2004", "DB3_A", 512.0)}


def fvc_rows(fvc_root: str, name: str) -> list[dict]:
    """The 800 images of one FVC subset in the sorted order of their file names <finger>_<impression>.tif."""
    edition, db, ppi = FVC_SETS[name]; d = f"{fvc_root}/{edition}/Dbs/{db}"
    rows = [dict(id=f[:-4], path=f"{d}/{f}", ppi=ppi) for f in sorted(os.listdir(d)) if f.endswith(".tif")]
    if len(rows) != 800:
        raise ValueError(f"{d}: {len(rows)} images, 800 expected")
    return rows


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _prepare(args):
    import cv2
    row, out_dir = args
    png, base = f"{out_dir}/{row['id']}.png", f"{out_dir}/{row['id']}"
    im = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE); f = 500.0 / float(row["ppi"])
    if abs(f - 1) > 1e-3:
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    cv2.imwrite(png, im); minutiae(png, base)
    return png, base + ".xyt"


def prepare(rows: list[dict], out_dir: str, workers: int = 6):
    """500 ppi PNG (SourceAFIS input) and MINDTCT .xyt of every image; returns the two path lists in row order.
    <out_dir>/prepared.json records the source (SHA-256) and resolution of every image; a directory prepared from other
    images or settings is refused, and the images are prepared again unless every PNG and .xyt is present."""
    os.makedirs(out_dir, exist_ok=True)
    rec = {r["id"]: {"sha256": _sha256(r["path"]), "ppi": float(r["ppi"])} for r in rows}
    mpath = f"{out_dir}/prepared.json"
    if os.path.exists(mpath):
        if json.load(open(mpath)) != rec:
            raise ValueError(f"{out_dir} was prepared from other images or resolutions: use another directory")
    elif any(n.endswith((".png", ".xyt")) for n in os.listdir(out_dir)):
        raise ValueError(f"{out_dir} holds prepared images without a record: use another directory")
    pngs = [f"{out_dir}/{r['id']}.png" for r in rows]; xyts = [f"{out_dir}/{r['id']}.xyt" for r in rows]
    if not (os.path.exists(mpath) and all(map(os.path.exists, pngs + xyts))):
        for x in xyts:                                     # minutiae() keeps an existing .xyt
            if os.path.exists(x):
                os.remove(x)
        with Pool(workers) as pool:
            pool.map(_prepare, [(r, out_dir) for r in rows], chunksize=4)
        json.dump(rec, open(mpath, "w"))
    return pngs, xyts


class SourceAFIS:
    """Client of the runner: one JSON request per line on stdin, one JSON reply per line on stdout."""

    def __init__(self, jar: str, timeout: float = 600):
        self.timeout = timeout
        self.proc = subprocess.Popen(["java", "-Xmx2g", "-jar", str(Path(jar).resolve())], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                     bufsize=1)
        self.replies = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def request(self, **kw):
        self.proc.stdin.write(json.dumps(kw) + "\n"); self.proc.stdin.flush()
        try:
            line = self.replies.get(timeout=self.timeout)
        except queue.Empty as e:
            self.proc.kill(); raise TimeoutError("SourceAFIS timed out") from e
        if line is None:
            raise RuntimeError(f"SourceAFIS exited: {self.proc.poll()}")
        r = json.loads(line)
        if not r["ok"]:
            raise RuntimeError(r["error"])
        return r

    def extract(self, sample_id: str, png: str, ppi: float = 500):
        return self.request(op="extract", id=sample_id, path=str(Path(png).resolve()), ppi=ppi)

    def match(self, probe: str, gallery: str) -> float:
        return float(self.request(op="match", probe=probe, gallery=gallery)["score"])

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _afis_chunk(args):
    jar, pngs, pairs = args
    with SourceAFIS(jar) as M:
        for k, p in enumerate(pngs):
            M.extract(str(k), p)
        return [M.match(str(i), str(j)) for i, j in pairs]


def sourceafis_scores(jar: str, pngs: list[str], pairs, workers: int = 6) -> np.ndarray:
    """SourceAFIS score of each pair (probe index, gallery index), split over `workers` runner processes."""
    pairs = [(int(i), int(j)) for i, j in pairs]; used = sorted({k for p in pairs for k in p})
    sub = [pngs[k] for k in used]; pos = {k: n for n, k in enumerate(used)}
    named = [(pos[i], pos[j]) for i, j in pairs]
    chunks = np.array_split(np.arange(len(named)), workers)
    with Pool(workers) as pool:
        parts = pool.map(_afis_chunk, [(jar, sub, [named[k] for k in c]) for c in chunks])
    return np.concatenate([np.asarray(p, np.float32) for p in parts])


def bozorth_scores(xyts: list[str], pairs, tmp_dir: str) -> np.ndarray:
    """BOZORTH3 score of each pair (probe index, gallery index): one `bozorth3 -p <probe> -G <list>` call per probe over
    the galleries it is paired with (each score depends only on its two minutiae files)."""
    pairs = [(int(i), int(j)) for i, j in pairs]; by = {}
    for n, (i, j) in enumerate(pairs):
        by.setdefault(i, []).append((j, n))
    out = np.zeros(len(pairs), np.float32); gl = f"{tmp_dir}/_gallery_{os.getpid()}.lis"
    for i, gs in by.items():
        open(gl, "w").write("\n".join(xyts[j] for j, _ in gs) + "\n")
        o = subprocess.run([nbis("bozorth3"), "-A", f"maxfiles={len(gs) + 10}", "-p", xyts[i], "-G", gl],
                           check=True, capture_output=True, text=True).stdout.split()
        if len(o) != len(gs):
            raise RuntimeError(f"bozorth3 returned {len(o)} scores for {len(gs)} galleries")
        out[[n for _, n in gs]] = np.array(o, np.float32)
    if os.path.exists(gl):
        os.remove(gl)
    return out


def fvc_pairs(n_fingers: int = 100, n_imp: int = 8):
    """Pairs of one FVC subset. Images are indexed in the sorted order of their file names <finger>_<impression>.tif
    (so finger 100 precedes finger 10). Genuine pairs: all pairs of the impressions of each finger, fingers in the
    order of their first image (2,800); impostor pairs: all pairs of the first impressions, fingers in numeric order
    (4,950). Returns the genuine pairs, the impostor pairs and the finger (as a string) of each genuine pair."""
    names = sorted(f"{f}_{i}.tif" for f in range(1, n_fingers + 1) for i in range(1, n_imp + 1))
    by = {}
    for k, n in enumerate(names):
        f, i = (int(x) for x in n[:-4].split("_")); by.setdefault(f, {})[i] = k
    gen = [(imps[a], imps[b]) for imps in by.values() for a, b in itertools.combinations(sorted(imps), 2)]
    imp = list(itertools.combinations([by[f][1] for f in sorted(by)], 2))
    owner = np.array([str(f) for f, imps in by.items() for _ in itertools.combinations(sorted(imps), 2)])
    return gen, imp, owner


def all_pairs(rows: list[dict]):
    """SD302 test protocol: every pair i < j; genuine = same subject and finger position, impostor = different
    subjects (pairs of the same subject and another finger are left out). rows need "subject" and "frgp"."""
    n = len(rows); i, j = np.triu_indices(n, 1)
    subj = np.array([r["subject"] for r in rows]); fg = np.array([r["frgp"] for r in rows])
    same = subj[i] == subj[j]; gen = same & (fg[i] == fg[j]); imp = ~same
    return list(zip(i[gen], j[gen])), list(zip(i[imp], j[imp]))


def query_gallery(rows: list[dict]):
    """N2N protocol: every query against every gallery image (rows need "side" = query | gallery, "subject", "frgp");
    genuine = same subject and finger position. Returns query indices, gallery indices and the genuine mask."""
    qi = [k for k, r in enumerate(rows) if r["side"] == "query"]; gi = [k for k, r in enumerate(rows) if r["side"] == "gallery"]
    kq = [(rows[k]["subject"], rows[k]["frgp"]) for k in qi]; kg = [(rows[k]["subject"], rows[k]["frgp"]) for k in gi]
    return qi, gi, np.array([[a == b for b in kg] for a in kq])


def set_pairs(name: str, rows: list[dict]):
    """Genuine and impostor pairs (probe index, gallery index) of one evaluation set, rows in the set's order: FVC subsets
    `fvc_pairs`, SD302_test `all_pairs`, N2N_plain every query against every gallery (row-major)."""
    if name in FVC_SETS:
        want = sorted(f"{f}_{i}" for f in range(1, 101) for i in range(1, 9))
        if [r["id"] for r in rows] != want:
            raise ValueError(f"{name}: rows are not the 800 images <finger>_<impression> in sorted order")
        gen, imp, _ = fvc_pairs(); return gen, imp
    if name == "SD302_test":
        return all_pairs(rows)
    if name == "N2N_plain":
        qi, gi, G = query_gallery(rows)
        allp = [(qi[a], gi[b]) for a in range(len(qi)) for b in range(len(gi))]; g = G.ravel()
        return [p for p, x in zip(allp, g) if x], [p for p, x in zip(allp, g) if not x]
    raise KeyError(name)
