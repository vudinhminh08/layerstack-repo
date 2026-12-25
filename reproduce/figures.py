"""Figures of the paper that are computed from data (matplotlib; PDF output).

  python reproduce/figures.py tstr --table results/tab_tstr_main_results.json --out figures/tstr.pdf
  python reproduce/figures.py fid_auc --table results/tab_fidelity.json --out figures/fid_auc.pdf
  python reproduce/figures.py coverage --layout <identity layout JSON> --out figures/coverage.pdf
  python reproduce/figures.py identity --ckpt <checkpoint> --inputs <model-identity inputs JSON> --k 153 --out figures/
S-fig:tstr: median and 95 % interval of our spoofs and of the retrained baseline, released weights (hollow diamonds),
floor and ceiling, and the difference ours - retrained baseline, per testing combination.
S-fig:fid_auc: AUC against FID for the 28 cells of Table tab:fid28.
S-fig:coverage: FLARE scores against another live capture of the same finger (generated: all testing fingers, three
seeds; real spoofs: cast fingers), the live impostor distribution and its threshold at FMR 0.1 %.
identity: the four channels of B (S-fig:representation) and the spoofs of the seven codes (fig:qualitative, and the
fingerprint images of fig:architecture_pipeline) for the model-built identity k = 153 rendered by the first generator
seed (noise key MH_153); the diagram itself is drawn by hand around these images.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ALL11  # noqa: E402


def fig_tstr(table, out):
    import matplotlib.pyplot as plt
    r = json.load(open(table)); x = np.arange(len(ALL11))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for key, off, lab in (("ours", -0.12, "Proposed"), ("abbas_retrained", 0.12, "Abbas (retrained)")):
        m = [r[c][key]["median"] for c in ALL11]; lo = [r[c][key]["lo"] for c in ALL11]; hi = [r[c][key]["hi"] for c in ALL11]
        a1.errorbar(x + off, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o", capsize=2, label=lab)
    a1.scatter(x, [r[c]["abbas_released"]["median"] for c in ALL11], marker="D", facecolors="none", edgecolors="k", label="Abbas (released)")
    a1.scatter(x, [r[c]["floor"]["median"] for c in ALL11], marker="_", c="gray", label="Floor")
    a1.scatter(x, [r[c]["ceiling"]["median"] for c in ALL11], marker="_", c="k", label="Ceiling")
    a1.set_ylabel("AUC (%)"); a1.legend(fontsize=7, ncol=3)
    d = [r[c]["ours_minus_abbas_retrained"] for c in ALL11]
    a2.errorbar(x, [v["diff"] for v in d], yerr=[[v["diff"] - v["lo"] for v in d], [v["hi"] - v["diff"] for v in d]], fmt="s", capsize=2)
    a2.axhline(0, c="k", lw=0.5); a2.set_ylabel("Proposed - retrained")
    a2.set_xticks(x); a2.set_xticklabels(ALL11, rotation=45, ha="right", fontsize=7)
    fig.tight_layout(); fig.savefig(out)


def fig_fid_auc(table, out):
    import matplotlib.pyplot as plt
    cells = json.load(open(table))["cells"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for arm, mk in (("ours", "o"), ("abbas_retrained", "s"), ("abbas_released", "D"), ("floor", "x")):
        c = [r for r in cells if r["arm"] == arm]
        ax.scatter([r["fid"] for r in c], [r["auc"] for r in c], marker=mk, label=arm)
    ax.set_xlabel("FID"); ax.set_ylabel("AUC (%)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out)


def fig_coverage(layout, out):
    import matplotlib.pyplot as plt
    from spoofgen import identity as ID
    lay = json.load(open(layout)); mats = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
    fig, axs = plt.subplots(1, 7, figsize=(18, 3), sharey=True)
    load = lambda k: (lambda z: ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist()))(np.load(lay[k]))  # noqa: E731
    for ax, m in zip(axs, mats):
        _, imp = load(f"live|{m[:2]}"); t = ID.threshold_at_fmr(imp, 0.001)
        gen = np.concatenate([list(load(f"ours_g{k}|{m}")[0].values()) for k in (1, 2, 3)]); real = list(load(f"real|{m}")[0].values())
        bins = np.linspace(0, 1, 41)
        ax.hist(imp, bins, density=True, alpha=.4, label="live impostor"); ax.hist(gen, bins, density=True, alpha=.5, label="generated")
        ax.hist(real, bins, density=True, alpha=.5, label="real spoof"); ax.axvline(t, c="k", lw=.8); ax.set_title(m, fontsize=8)
    axs[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out)


def fig_identity(ckpt, inputs, k, out_dir):
    import matplotlib.pyplot as plt
    import torch
    from spoofgen import model_identities as MI
    from spoofgen.generator import MATERIALS, load_generator, noise_seed, render, to_uint8
    inp = json.load(open(inputs)); ident = MI.build_identity(k, inp["shapes"], inp["periods"], inp["areas"])
    B = MI.encode_identity(ident).astype(np.float32); os.makedirs(out_dir, exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))
    for ax, ch, name, lim in zip(axs, B, ("support", "confidence", "cos", "sin"), ((0, 1), (0, 1), (-1, 1), (-1, 1))):
        ax.imshow(ch, cmap="gray", vmin=lim[0], vmax=lim[1]); ax.set_title(name); ax.axis("off")
    fig.savefig(f"{out_dir}/representation.pdf")
    G, _ = load_generator(ckpt); fig, axs = plt.subplots(1, 7, figsize=(18, 3))
    for i, (ax, m) in enumerate(zip(axs, MATERIALS)):
        o = render(G, torch.from_numpy(B)[None], torch.tensor([i]), [noise_seed(f"MH_{k:03d}", m)])
        ax.imshow(to_uint8(o[0, 0]), cmap="gray", vmin=0, vmax=255); ax.set_title(m, fontsize=8); ax.axis("off")
    fig.savefig(f"{out_dir}/qualitative.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["tstr", "fid_auc", "coverage", "identity"])
    ap.add_argument("--table"); ap.add_argument("--layout"); ap.add_argument("--ckpt"); ap.add_argument("--inputs")
    ap.add_argument("--k", type=int, default=153); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.which != "identity":
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    {"tstr": lambda: fig_tstr(a.table, a.out), "fid_auc": lambda: fig_fid_auc(a.table, a.out),
     "coverage": lambda: fig_coverage(a.layout, a.out), "identity": lambda: fig_identity(a.ckpt, a.inputs, a.k, a.out)}[a.which]()
