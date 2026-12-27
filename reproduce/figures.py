"""Figures of the paper that are computed from data (matplotlib; PDF output).

  python reproduce/figures.py tstr --table results/tab_tstr_main_results.json --out figures/tstr.pdf
  python reproduce/figures.py fid_auc --table results/tab_fidelity.json --out figures/fid_auc.pdf
  python reproduce/figures.py coverage --layout <identity layout JSON> --out figures/coverage.pdf
  python reproduce/figures.py identity --ckpt <checkpoint> --inputs <model-identity inputs JSON> --k 153 --out figures/
S-fig:tstr: (a) median and 95 % interval of our spoofs and of the retrained baseline, released weights (hollow
diamonds), floor and ceiling (gray and black ticks); (b) ours - retrained baseline, filled where the interval excludes
zero, dashed line at 10 AUC points.
S-fig:fid_auc: per combination, the four sources of Table tab:fid28 ordered by FID (tick labels), with a gray segment
joining ours and the retrained baseline.
S-fig:coverage: FLARE scores against another live capture of the same finger (generated: all testing fingers, three
seeds; real spoofs: cast fingers), the live impostor distribution and its threshold at FMR 0.1 %; panel titles give the
TMR of generated and of real spoofs. Histograms are normalized to unit area.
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


TRAIN = [("gb_latex", "GreenBit latex"), ("gb_ecoflex", "GreenBit ecoflex"), ("gb_gelatin", "GreenBit gelatin"),
         ("gb_woodglue", "GreenBit wood glue"), ("cm_bodydouble", "CrossMatch body double"),
         ("cm_ecoflex", "CrossMatch ecoflex"), ("cm_playdoh", "CrossMatch Play-Doh")]
HELD = [("gb_rtv", "GreenBit RTV"), ("gb_liquid_ecoflex", "GreenBit liquid ecoflex"),
        ("cm_gelatin", "CrossMatch gelatin"), ("cm_oomoo", "CrossMatch OOMOO")]
SHORT = {"gb_latex": "GB latex", "gb_ecoflex": "GB ecoflex", "gb_gelatin": "GB gelatin", "gb_woodglue": "GB wood glue",
         "cm_bodydouble": "CM body double", "cm_ecoflex": "CM ecoflex", "cm_playdoh": "CM Play-Doh"}
OURS, RETR, REL, FLOOR, CEIL = "#0072B2", "#D55E00", "#E69F00", "#7F7F7F", "#000000"   # Okabe-Ito
TEXTW = 7.16                                                                          # IEEE two-column width (inch)
FLARE_BINS = np.linspace(-0.3, 1, 131)                                                # scores clipped to [-0.3, 1]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "legend.handletextpad": 0.4})
    return plt


def save(fig, out):
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def fig_tstr(table, out):
    """(a) median and 95 % interval per arm; (b) ours - retrained baseline, filled when the interval excludes zero,
    dashed line at 10 AUC points."""
    plt = style()
    from matplotlib.lines import Line2D
    r = json.load(open(table)); rows = TRAIN + [None] + HELD; n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 3.5), sharey=True, gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.06))
    yt, yl = [], []
    for i, row in enumerate(rows):
        if row is None:
            continue
        d, lab = row; y = n - 1 - i; yt.append(y); yl.append(lab); e = r[d]
        for ax in (a1, a2):
            if i % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#f4f4f4", zorder=0, lw=0)
        a1.plot([e["floor"]["median"]] * 2, [y - 0.3, y + 0.3], color=FLOOR, lw=1.1, zorder=2)
        a1.plot([e["ceiling"]["median"]] * 2, [y - 0.3, y + 0.3], color=CEIL, lw=1.1, zorder=2)
        for src, col, mk, dy in ((e["ours"], OURS, "o", 0.14), (e["abbas_retrained"], RETR, "s", -0.14)):
            a1.plot([src["lo"], src["hi"]], [y + dy] * 2, color=col, lw=3.2, alpha=0.55, solid_capstyle="butt", zorder=3)
            a1.scatter(src["median"], y + dy, s=18, marker=mk, color=col, zorder=4, lw=0)
        a1.scatter(e["abbas_released"]["median"], y - 0.14, s=16, marker="D", facecolor="white", edgecolor=REL, lw=0.9, zorder=4)
        df = e["ours_minus_abbas_retrained"]; sig = df["lo"] > 0 or df["hi"] < 0
        a2.plot([df["lo"], df["hi"]], [y, y], color=OURS, lw=3.2, alpha=0.55, solid_capstyle="butt", zorder=3)
        a2.scatter(df["diff"], y, s=20, marker="o", facecolor=OURS if sig else "white", edgecolor=OURS, lw=0.9, zorder=4)
    sep = n - 1 - len(TRAIN)
    for ax in (a1, a2):
        ax.axhline(sep, color="#9a9a9a", lw=0.6, ls=(0, (3, 2)))
        ax.grid(axis="x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    a1.text(31, sep, "Held out from training", va="center", fontsize=7, style="italic", color="#4d4d4d",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    a1.set_yticks(yt, yl); a1.set_ylim(-0.6, n - 0.4); a1.set_xlim(30, 101); a1.set_xlabel("TSTR AUC (%)")
    a2.axvline(0, color="#333333", lw=0.7); a2.axvline(10, color="#333333", lw=0.6, ls=(0, (2, 2)))
    a2.set_xlim(-12, 60); a2.set_xticks([0, 10, 20, 40, 60]); a2.set_xlabel("Ours $-$ Abbas retrained (AUC points)")
    a1.set_title("(a) AUC per arm", fontsize=8, loc="left"); a2.set_title("(b) Difference, 95% CI", fontsize=8, loc="left")
    h = [Line2D([], [], color=OURS, marker="o", ms=4, lw=3, alpha=0.8, label="Ours"),
         Line2D([], [], color=RETR, marker="s", ms=4, lw=3, alpha=0.8, label="Abbas et al., retrained"),
         Line2D([], [], color=REL, marker="D", ms=4, mfc="white", lw=0, label="Abbas et al., released"),
         Line2D([], [], color=FLOOR, lw=1.1, label="Floor"), Line2D([], [], color=CEIL, lw=1.1, label="Ceiling"),
         Line2D([], [], color=OURS, marker="o", ms=4, mfc="white", lw=0, label="(b): CI includes 0")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.985), ncol=6, columnspacing=1.0, handlelength=1.5)
    save(fig, out)


def fig_fid_auc(table, out):
    """One panel per combination: the four sources ordered by FID (tick labels), gray segment joining ours and the
    retrained baseline."""
    plt = style()
    from matplotlib.lines import Line2D
    cells = json.load(open(table))["cells"]; by = {}
    if len(cells) != 28:
        raise ValueError(f"{len(cells)} cells, 28 expected")
    for c in cells:
        by.setdefault(c["m"], []).append(c)
    st = {"ours": (OURS, "o", True), "abbas_retrained": (RETR, "s", True), "abbas_released": (REL, "D", False),
          "floor": (FLOOR, "v", True)}
    fig, axs = plt.subplots(1, 7, figsize=(TEXTW, 2.05), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (m, _) in zip(axs, TRAIN):
        cs = sorted(by[m], key=lambda c: c["fid"])
        for x, c in enumerate(cs):
            col, mk, fill = st[c["arm"]]
            ax.scatter(x, c["auc"], s=22, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=0.9, zorder=3)
        xt = sorted(x for x, c in enumerate(cs) if c["arm"] in ("ours", "abbas_retrained"))
        ax.plot(xt, [cs[x]["auc"] for x in xt], color="#b5b5b5", lw=0.7, zorder=1)
        ax.set_xticks(range(4), [f"{c['fid']:.0f}" for c in cs], fontsize=6.5)
        ax.set_xlim(-0.5, 3.5); ax.set_title(SHORT[m], fontsize=7.5, pad=2); ax.grid(axis="y")
        if ax is not axs[0]:
            ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    axs[0].set_ylabel("TSTR AUC (%)"); axs[0].set_ylim(30, 103)
    fig.text(0.5, -0.06, "Sources ranked by increasing FID (tick labels: FID)", ha="center", fontsize=8)
    h = [Line2D([], [], color=st[a][0], marker=st[a][1], ms=4.5, lw=0, mfc=st[a][0] if st[a][2] else "white", label=l)
         for a, l in (("ours", "Ours"), ("abbas_retrained", "Abbas et al., retrained"),
                      ("abbas_released", "Abbas et al., released"), ("floor", "Floor"))]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, columnspacing=1.2)
    save(fig, out)


def fig_coverage(layout, out):
    """FLARE score densities per training domain; panel titles: TMR (%) at FMR 0.1 % of generated spoofs (mean over
    the three generator seeds) vs. real spoofs; a score is accepted when it reaches the live-live threshold."""
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from spoofgen import identity as ID
    lay = json.load(open(layout))
    load = lambda k: (lambda z: ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist()))(np.load(lay[k]))  # noqa: E731
    fig, axs = plt.subplots(2, 4, figsize=(TEXTW, 3.3), sharex=True); axs = axs.ravel()
    for i, (m, _) in enumerate(TRAIN):
        ax = axs[i]; _, imp = load(f"live|{m[:2]}"); imp = np.asarray(imp, float); t = ID.threshold_at_fmr(imp, 0.001)
        seeds = [np.asarray(list(load(f"ours_g{k}|{m}")[0].values()), float) for k in (1, 2, 3)]
        real = np.asarray(list(load(f"real|{m}")[0].values()), float)
        for v, col, kind, z, kb in ((imp, FLOOR, "fill", 1, 2), (np.concatenate(seeds), OURS, "fill", 2, 5), (real, CEIL, "step", 3, 5)):
            e = FLARE_BINS[::kb]; c = np.histogram(np.clip(v, -0.3, 1), e)[0].astype(float); dens = c / c.sum() / np.diff(e)
            if kind == "fill":
                ax.stairs(dens, e, fill=True, color=col, alpha=0.35 if col == OURS else 0.45, lw=0, zorder=z)
                ax.stairs(dens, e, color=col, lw=0.7, zorder=z)
            else:
                ax.stairs(dens, e, color=col, lw=0.9, zorder=z)
        ax.axvline(t, color="#4d4d4d", lw=0.8, ls=(0, (3, 2)), zorder=4)
        tg = 100 * np.mean([np.mean(v >= t) for v in seeds]); tr = 100 * np.mean(real >= t)
        ax.set_title(f"{SHORT[m]}\nTMR (%): {tg:.1f} vs. {tr:.1f}", fontsize=7.5, pad=2, linespacing=1.15)
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-0.3, 1.0); ax.set_ylim(0, None)
    for ax in axs[3:7]:
        ax.set_xlabel("FLARE score")
    axs[3].tick_params(labelbottom=True)
    for ax in (axs[0], axs[4]):
        ax.set_ylabel("Probability density")
    axs[7].axis("off")
    hd = [Patch(facecolor=FLOOR, alpha=0.45, label="Impostor (live, other finger)"),
          Patch(facecolor=OURS, alpha=0.35, edgecolor=OURS, label="Generated spoof vs. live"),
          Line2D([], [], color=CEIL, lw=0.9, label="Real spoof vs. live"),
          Line2D([], [], color="#4d4d4d", lw=0.8, ls=(0, (3, 2)), label="Threshold at 0.1% FMR")]
    axs[7].legend(handles=hd, loc="center", fontsize=7, handlelength=1.6)
    fig.subplots_adjust(hspace=0.62, wspace=0.08); save(fig, out)


def fig_identity(ckpt, inputs, k, out_dir):
    plt = style()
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
