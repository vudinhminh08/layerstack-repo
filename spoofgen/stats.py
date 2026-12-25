"""Statistics of every PAD table: AUC, APCER at fixed BPCER, gap bridged, and hierarchical bootstrap intervals.

Intervals (95 %, 2,000 resamples) resample generator seeds as whole groups, detector runs within each drawn seed,
and test subjects, so that the resampled unit is the person (Supplementary "Evaluation Metrics and Uncertainty
Estimation"). Live and spoof subjects are resampled separately because the two classes share no subject. A
difference between two arms applies the same subject weights to both and resamples their runs independently.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Run:
    """Scores of one detector run on one sensor-material combination; a higher score means more spoof-like."""

    live: np.ndarray
    spoof: np.ndarray
    live_people: np.ndarray
    spoof_people: np.ndarray
    detector: str
    group: str


def _weighted_auc(live, spoof, w_live, w_spoof) -> float:
    scores = np.concatenate([live, spoof])
    _, inv = np.unique(scores, return_inverse=True)
    n_levels = int(inv.max()) + 1
    live_at = np.bincount(inv[: len(live)], weights=w_live, minlength=n_levels)
    spoof_at = np.bincount(inv[len(live) :], weights=w_spoof, minlength=n_levels)
    live_below = np.concatenate([[0.0], np.cumsum(live_at)[:-1]])
    total = live_at.sum() * spoof_at.sum()
    if total == 0:
        raise ValueError("one class has no image")
    return float(100.0 * np.sum(spoof_at * (live_below + 0.5 * live_at)) / total)


def auc(live, spoof) -> float:
    """AUC in percent: probability that a spoof scores higher than a live image; ties count one half."""
    live, spoof = np.asarray(live, float), np.asarray(spoof, float)
    return _weighted_auc(live, spoof, np.ones(len(live)), np.ones(len(spoof)))


def apcer_at_bpcer(live, spoof, bpcer: float) -> float:
    """APCER (%) at the threshold for which at most a fraction `bpcer` of live images is called spoof
    (ISO/IEC 30107-3). The threshold is set on the scores given, i.e. on testing scores (oracle threshold)."""
    ordered = np.sort(np.asarray(live, float))[::-1]
    threshold = ordered[min(int(np.floor(bpcer * len(ordered))), len(ordered) - 1)]
    return float(100.0 * np.mean(np.asarray(spoof, float) <= threshold))


def gap_closure(value: float, floor: float, ceiling: float) -> float:
    """Gap bridged (%): 100 (value - floor) / (ceiling - floor); negative below the floor."""
    if ceiling <= floor:
        raise ValueError(f"ceiling {ceiling} must exceed floor {floor}")
    return 100.0 * (value - floor) / (ceiling - floor)


_COLS = {"sensor": ("sensor", "cam_bien"), "material": ("material", "vat_lieu"), "subject": ("subject", "nguoi"),
         "image": ("image", "anh"), "p_spoof": ("p_spoof",)}


def _col(row, key):
    for k in _COLS[key]:
        if k in row:
            return row[k]
    raise KeyError(key)


def load_run(path, material: str, detector: str, group: str) -> Run:
    """Read predictions.csv: live images of the material's sensor and spoofs of `material`, sorted by image name."""
    sensor = material.split("_", 1)[0]
    live, spoof = [], []
    with open(Path(path), newline="") as f:
        for row in csv.DictReader(f):
            if _col(row, "sensor") != sensor:
                continue
            item = (_col(row, "image"), _col(row, "subject"), float(_col(row, "p_spoof")))
            if _col(row, "material") == "live":
                live.append(item)
            elif _col(row, "material") == material:
                spoof.append(item)
    if not live or not spoof:
        raise ValueError(f"{path}: missing images for {material} (live {len(live)}, spoof {len(spoof)})")
    live.sort()
    spoof.sort()
    return Run(
        live=np.array([x[2] for x in live]),
        spoof=np.array([x[2] for x in spoof]),
        live_people=np.array([x[1] for x in live]),
        spoof_people=np.array([x[1] for x in spoof]),
        detector=detector,
        group=group,
    )


def _check_same_test_set(runs) -> None:
    first = runs[0]
    for run in runs[1:]:
        if not np.array_equal(run.live_people, first.live_people) or not np.array_equal(
            run.spoof_people, first.spoof_people
        ):
            raise ValueError("runs do not share the same test set")


def _person_weights(people, rng):
    names, inverse = np.unique(people, return_inverse=True)
    counts = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)))
    return counts[inverse].astype(float)


def _resample_runs(runs, rng):
    """Draw as many generator-seed groups as there are, with replacement; within each drawn group, resample its
    detector runs with replacement."""
    groups = sorted({r.group for r in runs})
    chosen = []
    for _ in groups:
        g = groups[rng.integers(len(groups))]
        members = [r for r in runs if r.group == g]
        chosen.extend(members[i] for i in rng.integers(len(members), size=len(members)))
    return chosen


def _median_auc(runs, w_live, w_spoof) -> float:
    return float(np.median([_weighted_auc(r.live, r.spoof, w_live, w_spoof) for r in runs]))


def bootstrap_median(runs, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median AUC over all runs with a 95 % interval from hierarchical bootstrap: generator seeds (whole groups),
    detector runs within each drawn seed, and test subjects (live and spoof subjects resampled separately)."""
    _check_same_test_set(runs)
    rng = np.random.default_rng(seed)
    first = runs[0]
    samples = [
        _median_auc(
            _resample_runs(runs, rng),
            _person_weights(first.live_people, rng),
            _person_weights(first.spoof_people, rng),
        )
        for _ in range(n_boot)
    ]
    per_run = [auc(r.live, r.spoof) for r in runs]
    return {
        "median": float(np.median(per_run)),
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "min": float(min(per_run)),
        "max": float(max(per_run)),
        "runs": per_run,
        "n_runs": len(runs),
        "n_groups": len({r.group for r in runs}),
    }


def bootstrap_diff(runs_a, runs_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference of median AUC a - b: both arms share the subject weights of each resample, runs are resampled
    independently per arm."""
    detectors = {r.detector for r in list(runs_a) + list(runs_b)}
    if len(detectors) != 1:
        raise ValueError(f"cannot compare different detectors: {sorted(detectors)}")
    _check_same_test_set(list(runs_a) + list(runs_b))
    rng = np.random.default_rng(seed)
    first = runs_a[0]
    samples = []
    for _ in range(n_boot):
        w_live = _person_weights(first.live_people, rng)
        w_spoof = _person_weights(first.spoof_people, rng)
        samples.append(
            _median_auc(_resample_runs(runs_a, rng), w_live, w_spoof)
            - _median_auc(_resample_runs(runs_b, rng), w_live, w_spoof)
        )
    return {
        "diff": float(
            np.median([auc(r.live, r.spoof) for r in runs_a]) - np.median([auc(r.live, r.spoof) for r in runs_b])
        ),
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "n_runs_a": len(runs_a),
        "n_runs_b": len(runs_b),
    }


def median_apcer(runs, bpcer: float) -> float:
    """Median APCER (%) over runs at the given BPCER (oracle threshold on the testing scores of each run)."""
    return float(np.median([apcer_at_bpcer(r.live, r.spoof, bpcer) for r in runs]))


def _weighted_apcer(run, w_live, w_spoof, bpcer):
    wl, ws = np.asarray(w_live).astype(np.int64), np.asarray(w_spoof).astype(np.int64)
    return apcer_at_bpcer(np.repeat(run.live, wl), np.repeat(run.spoof, ws), bpcer)


def bootstrap_diff_apcer(runs_a, runs_b, bpcer: float, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference of median APCER a - b (%) with the same hierarchical resampling as `bootstrap_diff` (subject weights
    are integer multinomial counts, applied by repeating each image's score)."""
    detectors = {r.detector for r in list(runs_a) + list(runs_b)}
    if len(detectors) != 1:
        raise ValueError(f"cannot compare different detectors: {sorted(detectors)}")
    _check_same_test_set(list(runs_a) + list(runs_b))
    rng = np.random.default_rng(seed)
    first = runs_a[0]
    samples = []
    for _ in range(n_boot):
        w_live = _person_weights(first.live_people, rng)
        w_spoof = _person_weights(first.spoof_people, rng)
        med = lambda rs: float(np.median([_weighted_apcer(r, w_live, w_spoof, bpcer) for r in rs]))  # noqa: E731
        samples.append(med(_resample_runs(runs_a, rng)) - med(_resample_runs(runs_b, rng)))
    return {"diff": median_apcer(runs_a, bpcer) - median_apcer(runs_b, bpcer),
            "lo": float(np.percentile(samples, 2.5)), "hi": float(np.percentile(samples, 97.5)),
            "n_runs_a": len(runs_a), "n_runs_b": len(runs_b), "bpcer": bpcer}
