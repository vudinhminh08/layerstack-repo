"""Table tab:identity_main (and S-tab:flare_identity_results, S-tab:paired_tmr): FLARE TMR of generated spoofs and
real casts.

Inputs: FLARE score matrices (npz with `mat`, `qn`, `gn`, written by `spoofgen.identity.run_flare` + numpy.savez)
  scores/<arm>/<material>.npz   arm in ours_g1, ours_g2, ours_g3 (all testing fingers) and real (the real spoof of each
                                cast finger), each query matched against its gallery capture and the galleries of the
                                other fingers
  scores/live/<sensor>.npz      prepared live queries of the testing fingers (impostor pairs -> thresholds)
Thresholds at FMR 1 % and 0.1 % from the live impostor scores of the sensor. TMR over all testing fingers is the mean
over the three generator seeds. On the cast fingers (fingers with a real spoof), the per-finger acceptance averaged
over the seeds is compared with the real spoof's acceptance; the paired difference has a 95 % interval from 2,000
bootstrap resamples of subjects.

With --other <prefix> (e.g. binary, for the binary-map generators other_g1..3 scored like ours), the script also reports
that arm's TMR and the paired difference ours - other over all testing fingers (per-finger acceptance averaged over the
seeds; 95 % interval from 2,000 subject resamples), as in Section IV-C. Fingers without a real spoof ("uncast") are
counted and their TMR reported.

  python reproduce/tab_identity_main.py [--scores scores] [--layout layout.json] [--other binary] [--out ...]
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


def load(path):
    z = np.load(path)
    return ID.split_scores(z["mat"], z["qn"].tolist(), z["gn"].tolist())


def table(path_of, other=None) -> dict:
    out = {}
    others = [f"{other}_g{k}" for k in (1, 2, 3)] if other else []
    for m in MATS:
        _, imp_live = load(path_of("live", m[:2]))
        gen = {a: load(path_of(a, m))[0] for a in OURS + ["real"] + others}
        row = {"n": len(gen[OURS[0]])}
        for f in ID.FMRS:
            t = ID.threshold_at_fmr(imp_live, f)
            per_seed = []
            for a in OURS:
                ks = sorted(gen[a]); own = [ID.subject_of_key(k) for k in ks]
                per_seed.append(ID.rate(np.array([gen[a][k] >= t for k in ks], float), own)[0])
            row[f"tmr_{f}"] = {"mean": float(np.mean(per_seed)), "per_seed": per_seed}
            ks = sorted(set(gen["real"]).intersection(*[set(gen[a]) for a in OURS])); own = [ID.subject_of_key(k) for k in ks]
            ours = np.mean([[gen[a][k] >= t for k in ks] for a in OURS], 0); real = np.array([gen["real"][k] >= t for k in ks], float)
            row[f"cast_{f}"] = {"n_cast": len(ks), "ours": float(ours.mean()), "real": float(real.mean()),
                                "ours_minus_real": ID.paired_difference(ours, real, own)}
            allk = sorted(gen[OURS[0]]); unc = [k for k in allk if k not in gen["real"]]
            acc = {k: np.mean([gen[a][k] >= t for a in OURS]) for k in allk}
            row[f"uncast_{f}"] = {"n_uncast": len(unc), "ours": float(np.mean([acc[k] for k in unc])) if unc else None}
            if others:
                ow = [ID.subject_of_key(k) for k in allk]
                oth = np.mean([[gen[a][k] >= t for k in allk] for a in others], 0)
                row[f"{other}_{f}"] = {"tmr": float(oth.mean()), "ours_minus_other": ID.paired_difference([acc[k] for k in allk], oth, ow)}
        out[m] = row
        c = row["cast_0.001"]
        print(f"{m:14s} n {row['n']:3d} TMR {100 * row['tmr_0.01']['mean']:5.1f} / {100 * row['tmr_0.001']['mean']:5.1f} | "
              f"cast {c['n_cast']} ours {100 * c['ours']:5.1f} real {100 * c['real']:5.1f} diff {100 * c['ours_minus_real'][0]:+5.1f} "
              f"[{100 * c['ours_minus_real'][1][0]:+.1f}; {100 * c['ours_minus_real'][1][1]:+.1f}]")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="scores"); ap.add_argument("--layout"); ap.add_argument("--other", default="")
    ap.add_argument("--out", default="results/tab_identity_main.json")
    a = ap.parse_args()
    lay = json.load(open(a.layout)) if a.layout else {}
    path_of = lambda arm, key: lay.get(f"{arm}|{key}", f"{a.scores}/{arm}/{key}.npz")  # noqa: E731
    res = table(path_of, a.other or None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
