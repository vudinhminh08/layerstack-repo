"""Pair scores of one reader (B or raw image) on one evaluation set, for scripts/representation_input.py.

  python scripts/reader_scores.py --ckpt runs/reader/B_seed0.pt --system B --seed 0 --set FVC2000_DB1_A \
      --arrays aligned/FVC2000_DB1_A.npy --rows <rows JSON> --scores scores/reader

--arrays: (n, C, 256, 256) int8 aligned inputs of the set (`reader.aligned_b` for B; the aligned image for the raw-image
reader), in the order of the rows; --rows: the rows of the set as for scripts/matcher_scores.py (for an FVC subset, its
800 images in sorted file-name order, e.g. from `matchers.fvc_rows`). Writes <scores>/<set>__<system>__seed<seed>.npz
with "gen" and "imp" in the order of `matchers.set_pairs`.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import matchers as MT, reader as RD  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--system", required=True, choices=["B", "raw_image"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--arrays", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--scores", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = json.load(open(a.rows)); X = np.load(a.arrays, mmap_mode="r")
    if len(X) != len(rows):
        raise SystemExit(f"{len(X)} arrays for {len(rows)} rows")
    gen, imp = MT.set_pairs(a.set, rows)
    net, ch = RD.load_reader(a.ckpt, a.device)
    g, i = RD.pair_scores(net, X, gen, imp, ch, a.device)
    os.makedirs(a.scores, exist_ok=True)
    np.savez(f"{a.scores}/{a.set}__{a.system}__seed{a.seed}.npz", gen=g, imp=i)
    print(a.set, a.system, a.seed, len(g), "genuine", len(i), "impostor")
