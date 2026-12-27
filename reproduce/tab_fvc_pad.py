"""Table S-tab:fvc_pad: TSTR AUC (%) with spoofs rendered from 200 FVC2004 fingers (DB1_A and DB2_A, first impression)
by our generator and by the image-input variant (3 generator seeds x 10 detector seeds each), the difference ours -
image (95 % interval, seed 3), and ours with LivDet2015 training sources (Table S-tab:tstr_main_results).
Arms (layout keys "fvc/<arm>"): ours_g1..3, image_g1..3."""
import argparse

from common import ALL11, Arms, dump, stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs"); ap.add_argument("--layout"); ap.add_argument("--out", default="results/tab_fvc_pad.json")
    a = ap.parse_args(); A = Arms(a.runs, a.layout); out = {}
    g = lambda arm, c: [r for k in (1, 2, 3) for r in A.runs_of(f"fvc/{arm}_g{k}", c, group=f"{arm}_g{k}", expect=10)]  # noqa: E731
    for c in ALL11:
        o, i = g("ours", c), g("image", c)
        r = {"ours": stats.bootstrap_median(o, seed=1), "image": stats.bootstrap_median(i, seed=1),
             "ours_minus_image": stats.bootstrap_diff(o, i, seed=3),
             "ours_livdet": stats.bootstrap_median(A.pooled(["ours_g1", "ours_g2", "ours_g3"], c, expect=10), seed=1)["median"]}
        out[c] = r; d = r["ours_minus_image"]
        print(f"{c:18s} ours {r['ours']['median']:5.1f} [{r['ours']['lo']:.1f}; {r['ours']['hi']:.1f}] image {r['image']['median']:5.1f} "
              f"[{r['image']['lo']:.1f}; {r['image']['hi']:.1f}] diff {d['diff']:+.1f} [{d['lo']:+.1f}; {d['hi']:+.1f}] livdet {r['ours_livdet']:.1f}")
    dump(out, a.out)
