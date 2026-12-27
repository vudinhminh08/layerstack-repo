"""Shared helpers of the table scripts.

Predictions of one arm are found through a layout: a JSON file {arm: glob} whose globs match the predictions.csv of
the detector runs (one per detector seed). Without a layout, arm X is read from <runs>/X/s*/predictions.csv, which is
where `python -m spoofgen.pad.train --out <runs>/X/s<k>` writes them.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import stats  # noqa: E402

TRAIN7 = ["gb_latex", "gb_ecoflex", "gb_gelatin", "gb_woodglue", "cm_bodydouble", "cm_ecoflex", "cm_playdoh"]
HELD_OUT = ["gb_rtv", "gb_liquid_ecoflex", "cm_gelatin", "cm_oomoo"]
ALL11 = TRAIN7 + HELD_OUT


class Arms:
    def __init__(self, runs: str = "runs", layout: str | None = None, detector: str = "mosfpad"):
        self.runs = runs
        self.layout = json.load(open(layout)) if layout else {}
        self.detector = detector

    def paths(self, arm: str) -> list[str]:
        pattern = self.layout.get(arm, f"{self.runs}/{arm}/s*/predictions.csv")
        ps = sorted(glob.glob(pattern))
        return [p for p in ps if re.search(r"s\d+/[^/]+\.csv$", p)]

    def runs_of(self, arm: str, combo: str, group: str | None = None, expect: int | None = None):
        """Runs of one arm on one combination. Each detector seed (directory s<k>) may appear once; with expect=n the
        runs must be exactly those of detector seeds 1..n."""
        ps = self.paths(arm)
        seeds = [int(re.search(r"s(\d+)/[^/]+\.csv$", p).group(1)) for p in ps]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"arm {arm}: repeated detector seeds {sorted(seeds)}")
        if expect is not None and sorted(seeds) != list(range(1, expect + 1)):
            raise ValueError(f"arm {arm}: detector seeds {sorted(seeds)}, seeds 1..{expect} expected")
        return [stats.load_run(p, combo, detector=self.detector, group=group or arm) for p in ps]

    def pooled(self, arms: list[str], combo: str, expect: int | None = None):
        """Runs of several generator seeds; each seed is one bootstrap group."""
        return [r for a in arms for r in self.runs_of(a, combo, expect=expect)]


def dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)
