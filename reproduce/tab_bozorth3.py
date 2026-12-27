"""Table S-tab:bozorth3: BOZORTH3 TMR (%) at FMR 0.1 % of generated spoofs (all testing fingers, mean over three
generator seeds) and of real spoofs (cast fingers).

Inputs: MINDTCT minutiae (`spoofgen.identity.minutiae`) in one directory:
  g_<sensor>_<finger>.xyt       gallery capture of each testing finger (another live capture of the same finger)
  <material>_<arm>_<finger>.xyt query: arm in ours_g1, ours_g2, ours_g3, real
Each query is compared with its gallery and with the galleries of 10 other fingers; the threshold is the 99.9 % quantile
("higher") of the impostor scores of that arm, and a genuine score is accepted when it exceeds the threshold. For our
arms the 10 fingers are drawn per query with default_rng(20261204), restarted for every arm (one draw of 11 fingers
without replacement, fingers of the same person removed, first 10 kept). For the real spoofs the 10 fingers of each
query are those of the paper, read from --real-impostors (JSON {material: {query finger: [10 gallery fingers]}}, part of
the split lists available on request).

  NBIS_BIN=<nbis/bin> python reproduce/tab_bozorth3.py --xyt <dir> --fingers <fingers.json> --real-impostors <JSON> [--out ...]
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


def real_tmr(X, m, fingers, impostors, name="real"):
    """Real spoofs of material m (cast fingers) against their gallery and the paper's 10 impostor galleries per query."""
    s = m[:2]; pool = [st for st in fingers[s] if os.path.exists(f"{X}/g_{s}_{st}.xyt")]
    sts = [st for st in pool if os.path.exists(f"{X}/{m}_{name}_{st}.xyt")]
    if sorted(sts) != sorted(impostors[m]):
        raise ValueError(f"{m}: real-spoof queries differ from the impostor manifest")
    gen, imp = {}, []
    for st in sts:
        others = impostors[m][st]
        if len(others) != 10 or any(k.split("_")[:2] == st.split("_")[:2] or k not in pool for k in others):
            raise ValueError(f"{m} {st}: invalid impostor galleries")
        sc = ID.bozorth(f"{X}/{m}_{name}_{st}.xyt", [f"{X}/g_{s}_{st}.xyt"] + [f"{X}/g_{s}_{k}.xyt" for k in others])
        gen[f"S{st.split('_')[0]}F{ID.frgp(st.split('_')[1])}"] = sc[0]; imp += sc[1:]
    t = float(np.quantile(np.array(imp), 0.999, method="higher")); ks = sorted(gen); own = [ID.subject_of_key(k) for k in ks]
    return {"n": len(ks), "threshold": t, "tmr": ID.rate(np.array([gen[k] > t for k in ks], float), own)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xyt", required=True); ap.add_argument("--fingers", required=True)
    ap.add_argument("--real-impostors", required=True, help="JSON {material: {query finger: [10 gallery fingers]}}")
    ap.add_argument("--arm-names", default="", help="optional JSON {arm: name used in file names}")
    ap.add_argument("--out", default="results/tab_bozorth3.json")
    a = ap.parse_args()
    fingers = json.load(open(a.fingers)); names = json.load(open(a.arm_names)) if a.arm_names else {}
    impostors = json.load(open(a.real_impostors))
    out = {}
    for m in MATS:
        r = {arm: arm_tmr(a.xyt, m, names.get(arm, arm), fingers) for arm in OURS}
        r["real"] = real_tmr(a.xyt, m, fingers, impostors, names.get("real", "real"))
        r["ours_mean"] = float(np.mean([r[x]["tmr"][0] for x in OURS]))
        out[m] = r
        print(f"{m:14s} ours {100 * r['ours_mean']:5.1f} real {100 * r['real']['tmr'][0]:5.1f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
