"""Image sets of the TSTR protocol: live and real testing spoof sets, real training spoofs, the selected sources, and
the floor (the selected live images labelled as spoofs).

  python scripts/build_pad_sets.py --livdet2015 <root> --b-dir <B directory> --out <pad dir>
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen.pad import data as P  # noqa: E402

TRAIN_CODES = ("cm_bodydouble", "cm_ecoflex", "cm_playdoh", "gb_ecoflex", "gb_gelatin", "gb_latex", "gb_woodglue")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--livdet2015", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P.build_livdet2015_sets(a.livdet2015, a.out)
    idx = json.load(open(f"{a.b_dir}/spoof_cache_Training/index.json"))
    for m in TRAIN_CODES:                                   # ceiling: real training spoofs
        shutil.copyfile(f"{a.b_dir}/spoof_cache_Training/{m}.npy", f"{a.out}/real_Training_{m}.npy")
        json.dump({"sources": [], "subjects": []}, open(f"{a.out}/real_Training_{m}.json", "w"))
    sources = P.select_sources(a.b_dir, list(TRAIN_CODES), {m: idx[m][0] for m in TRAIN_CODES})
    json.dump(sources, open(f"{a.out}/sources.json", "w"), indent=1)
    for s in ("gb", "cm"):                                  # floor: the selected live images, unchanged
        arr, meta = P.load_set(a.out, f"live_Training_{s}")
        pos = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(meta["sources"])}
        for m in [c for c in TRAIN_CODES if c.startswith(s)]:
            stems = [os.path.splitext(os.path.basename(p))[0] for p in sources[m]]
            P.write_set(a.out, f"synth_live_{m}", [np.asarray(arr[pos[t]]) for t in stems],
                        [meta["sources"][pos[t]] for t in stems])
    print("pad sets written to", a.out)


if __name__ == "__main__":
    main()
