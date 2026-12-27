"""Tables S-tab:sfinge and S-tab:model_identity (TSTR AUC on LivDet2015 with spoofs rendered from 200 SFinGe fingers and
from 200 model-built identities; 3 generator seeds x 10 detector seeds per arm).

S-tab:sfinge: ours, image-input variant, image + mask; Diff. = ours - image + mask (95 % interval, seed 3); LivDet =
ours with LivDet2015 training sources (Table S-tab:tstr_main_results).
S-tab:model_identity: model-built identities, floor, model - floor (seed 3).
Arms (layout keys "sources/<arm>_g<k>" and "sources/floor"): ours_sfinge, image_sfinge, imask_sfinge, ours_model.
"""
import argparse

from common import ALL11, Arms, dump, stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_sfinge_model.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {"sfinge": {}, "model": {}}
    g = lambda arm, c: [r for k in (1, 2, 3) for r in A.runs_of(f"sources/{arm}_g{k}", c, group=f"{arm}_g{k}", expect=10)]  # noqa: E731
    for c in ALL11:
        ours, img, msk, mod = g("ours_sfinge", c), g("image_sfinge", c), g("imask_sfinge", c), g("ours_model", c)
        fl = A.runs_of("sources/floor", c, group="floor", expect=10); liv = A.pooled(["ours_g1", "ours_g2", "ours_g3"], c, expect=10)
        s = {"ours": stats.bootstrap_median(ours, seed=1), "image": stats.bootstrap_median(img, seed=1),
             "image_mask": stats.bootstrap_median(msk, seed=1), "ours_minus_image_mask": stats.bootstrap_diff(ours, msk, seed=3),
             "ours_minus_image": stats.bootstrap_diff(ours, img, seed=3), "livdet": stats.bootstrap_median(liv, seed=1)["median"]}
        m = {"model": stats.bootstrap_median(mod, seed=1), "floor": stats.bootstrap_median(fl, seed=2),
             "model_minus_floor": stats.bootstrap_diff(mod, fl, seed=3)}
        out["sfinge"][c], out["model"][c] = s, m
        d, e = s["ours_minus_image_mask"], m["model_minus_floor"]
        print(f"{c:18s} SFinGe ours {s['ours']['median']:5.1f} image {s['image']['median']:5.1f} mask {s['image_mask']['median']:5.1f} "
              f"diff {d['diff']:+.1f} [{d['lo']:+.1f}; {d['hi']:+.1f}] | model {m['model']['median']:5.1f} floor {m['floor']['median']:5.1f} "
              f"diff {e['diff']:+.1f} [{e['lo']:+.1f}; {e['hi']:+.1f}]")
    dump(out, a.out)
