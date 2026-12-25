"""Table S-tab:bozorth3: BOZORTH3 TMR (%) at FMR 0.1 % of generated spoofs (all testing fingers, mean over three
generator seeds) and of real spoofs (cast fingers).

Inputs: MINDTCT minutiae (`spoofgen.identity.minutiae`) in one directory:
  g_<sensor>_<finger>.xyt       gallery capture of each testing finger (another live capture of the same finger)
  <material>_<arm>_<finger>.xyt query: arm in ours_g1, ours_g2, ours_g3, real
Each query is compared with its gallery and with the galleries of 10 other fingers drawn per query; the threshold is the
99.9 % quantile ("higher") of the impostor scores of that arm, and a genuine score is accepted when it exceeds the
threshold. For our arms the draws use default_rng(20261204) restarted for every arm. The real-spoof column comes from a
run that scored, with one shared default_rng(20261204) stream, the live queries of both sensors and then, for each
material in the order cm_bodydouble, cm_ecoflex, cm_playdoh, gb_ecoflex, gb_gelatin, gb_latex, gb_woodglue, six other
generator arms (one draw per testing finger each) before the real spoofs; `real_tmr` advances the stream by the same
draws, so its impostor galleries are those of the paper.

  NBIS_BIN=<nbis/bin> python reproduce/tab_bozorth3.py --xyt <dir> --fingers <fingers.json> [--out ...]
fingers.json: {"gb": [finger names], "cm": [...]} in the order of the testing-finger list (`identity.testing_fingers`).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import identity as ID  # noqa: E402

MATS = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
OURS = ["ours_g1", "ours_g2", "ours_g3"]


def arm_tmr(X, m, arm, fingers, n_imp=10, seed=20261204):
    s = m[:2]
    pool = [st for st in fingers[s] if os.path.exists(f"{X}/g_{s}_{st}.xyt")]
    rng = np.random.default_rng(seed)
    sts = [st for st in pool if os.path.exists(f"{X}/{m}_{arm}_{st}.xyt")]
    gen, imp = {}, []
    for st in sts:
        others = [pool[i] for i in rng.choice(len(pool), n_imp + 1, replace=False) if pool[i].split("_")[:2] != st.split("_")[:2]][:n_imp]
        sc = ID.bozorth(f"{X}/{m}_{arm}_{st}.xyt", [f"{X}/g_{s}_{st}.xyt"] + [f"{X}/g_{s}_{k}.xyt" for k in others])
        gen[f"S{st.split('_')[0]}F{ID.frgp(st.split('_')[1])}"] = sc[0]; imp += sc[1:]
    t = float(np.quantile(np.array(imp), 0.999, method="higher")); ks = sorted(gen); own = [ID.subject_of_key(k) for k in ks]
    return {"n": len(ks), "threshold": t, "tmr": ID.rate(np.array([gen[k] > t for k in ks], float), own)}


STREAM_ORDER = ["cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue"]
N_OTHER_ARMS = 6


def real_tmr(X, m, fingers, n_imp=10, seed=20261204, live_queries=None):
    """Real spoofs of material m (cast fingers), with the impostor draws of the shared reference stream.
    live_queries: {sensor: number of live queries scored first} (default: all fingers with a gallery)."""
    pools = {s: [st for st in fingers[s] if os.path.exists(f"{X}/g_{s}_{st}.xyt")] for s in ("gb", "cm")}
    rng = np.random.default_rng(seed)
    for s in ("gb", "cm"):
        for _ in range((live_queries or {}).get(s, len(pools[s]))):
            rng.choice(len(pools[s]), n_imp + 1, replace=False)
    for mm in STREAM_ORDER:
        s = mm[:2]
        for _ in range(N_OTHER_ARMS * len(pools[s])):
            rng.choice(len(pools[s]), n_imp + 1, replace=False)
        sts = [st for st in pools[s] if os.path.exists(f"{X}/{mm}_that_{st}.xyt") or os.path.exists(f"{X}/{mm}_real_{st}.xyt")]
        if mm == m:
            break
        for _ in sts:
            rng.choice(len(pools[s]), n_imp + 1, replace=False)
    s = m[:2]; pool = pools[s]; gen, imp = {}, []
    name = "that" if os.path.exists(f"{X}/{m}_that_{sts[0]}.xyt") else "real"
    for st in sts:
        others = [pool[i] for i in rng.choice(len(pool), n_imp + 1, replace=False) if pool[i].split("_")[:2] != st.split("_")[:2]][:n_imp]
        sc = ID.bozorth(f"{X}/{m}_{name}_{st}.xyt", [f"{X}/g_{s}_{st}.xyt"] + [f"{X}/g_{s}_{k}.xyt" for k in others])
        gen[f"S{st.split('_')[0]}F{ID.frgp(st.split('_')[1])}"] = sc[0]; imp += sc[1:]
    t = float(np.quantile(np.array(imp), 0.999, method="higher")); ks = sorted(gen); own = [ID.subject_of_key(k) for k in ks]
    return {"n": len(ks), "threshold": t, "tmr": ID.rate(np.array([gen[k] > t for k in ks], float), own)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xyt", required=True); ap.add_argument("--fingers", required=True)
    ap.add_argument("--arm-names", default="", help="optional JSON {arm: name used in file names}")
    ap.add_argument("--out", default="results/tab_bozorth3.json")
    a = ap.parse_args()
    fingers = json.load(open(a.fingers)); names = json.load(open(a.arm_names)) if a.arm_names else {}
    out = {}
    for m in MATS:
        r = {arm: arm_tmr(a.xyt, m, names.get(arm, arm), fingers) for arm in OURS}
        r["real"] = real_tmr(a.xyt, m, fingers)
        r["ours_mean"] = float(np.mean([r[x]["tmr"][0] for x in OURS]))
        out[m] = r
        print(f"{m:14s} ours {100 * r['ours_mean']:5.1f} real {100 * r['real']['tmr'][0]:5.1f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
