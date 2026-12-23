"""Check 2018 fixation-based glance rates using the published 2 kHz counts.

The default check uses the saved predictions. With --refit, SciPy is required
to repeat the leave-one-video-out calibration and verify the predictions.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from dial_model import Operator, load_fold, load_stimulus, predict
from recordings import load_recordings

DATA = Path(__file__).resolve().parents[1] / "data"
BANDS = ("003", "005", "012", "020", "032", "048")
GRID = np.linspace(-5, 3, 65)


def rates(table, prefix):
    """Columns are sorted by bandwidth, irrespective of screen position."""
    return np.column_stack([table[f"{prefix}_{band}"] for band in BANDS])


def paired_gain(code, baseline, calibrated):
    """Resample operators with all their recordings, keeping predictions fixed."""
    _, index, n = np.unique(code, return_inverse=True, return_counts=True)
    total = np.bincount(index, weights=baseline - calibrated)
    rng = np.random.default_rng(81531)
    draw = rng.integers(len(n), size=(5000, len(n)))
    gain = total[draw].sum(axis=1) / n[draw].sum(axis=1)
    lo, hi = np.percentile(gain, [2.5, 97.5])
    print(f"MAE reduction {total.sum() / n.sum():.6f} glances/s (95% interval {lo:.6f} to {hi:.6f})")
    print(f"Lower mean error for {sum(total > 0)} of {len(n)} operators")


def estimate(curve, target):
    """Invert the increasing branch of expected rate versus pace."""
    from scipy.interpolate import PchipInterpolator

    stop = np.flatnonzero(np.diff(curve) <= 0)
    end = stop[0] + 1 if len(stop) else len(curve)
    if not curve[0] <= target <= curve[end - 1]:
        raise ValueError("Rate outside the calibration range")
    return float(PchipInterpolator(curve[:end], GRID[:end])(target))


def refit(table, observed, saved):
    metadata = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    video, code = table["video"], table["code"]
    stimuli = {v: load_stimulus(v) for v in np.unique(video)}
    target = observed.sum(axis=1)
    for held in stimuli:
        train = video != held
        weights = load_fold(held)

        def prediction(v, profile):
            angle, velocity = stimuli[v]
            return predict(angle, weights, profile, velocity=velocity).glance_rate_hz

        # Use the same shared spatial coefficients for every calibration curve.
        curves = {
            v: np.array([prediction(v, Operator(pace=b)).sum() for b in GRID])
            for v in stimuli if v != held
        }
        shared = estimate(np.mean(list(curves.values()), axis=0), target[train].mean())
        order = np.argsort(metadata["videos"][held - 1]["bw"])
        group = prediction(held, Operator(pace=shared))[order]
        records = load_recordings(held)
        profiles = dict(zip(records.codes, records.profiles))
        for i in np.flatnonzero(~train):
            other = train & (code == code[i])
            curve = np.mean([curves[v] for v in video[other]], axis=0)
            pace = estimate(curve, target[other].mean())
            # The stored position contrasts also exclude the held-out video.
            personal = replace(profiles[code[i]], pace=pace)
            expected = [
                group,
                prediction(held, Operator(pace=pace))[order],
                prediction(held, personal)[order],
            ]
            actual = [saved[name][i] for name in ("shared", "pace", "personal")]
            np.testing.assert_allclose(
                [shared, pace], [table["shared_pace"][i], table["personal_pace"][i]],
                rtol=0, atol=1e-7,
            )
            np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-7)
        print(f"Video {held} verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="repeat calibration (slower)")
    args = parser.parse_args()
    table = np.genfromtxt(DATA / "glances.csv", delimiter=",", names=True, dtype=None)
    video, code = table["video"], table["code"]
    observed = rates(table, "n") / 90
    saved = {name: rates(table, name) for name in ("shared", "pace", "personal")}
    other_mean = np.array([
        observed[(video != v) & (code == c)].mean(axis=0) for v, c in zip(video, code)
    ])
    print(f"{len(table)} recordings, mean total rate {observed.sum(axis=1).mean():.6f} glances/s")
    print("Prediction      Total MAE and per-dial MAE in glances/s")
    print("Source glances", round(90 * observed.sum()))
    assert set(zip(video, code)) == {
        (v, c) for v in range(1, 8) for c in load_recordings(v).codes
    }
    errors = {}
    dial_errors = {}
    for name, predicted in {"other videos": other_mean, **saved}.items():
        difference = predicted - observed
        errors[name] = np.abs(difference.sum(axis=1))
        dial_errors[name] = np.abs(difference).mean(axis=1)
        print(f"{name:15} {errors[name].mean():15.6f} {np.abs(difference).mean():20.6f}")
    for baseline in ("shared", "other videos"):
        print(f"Personal calibration compared with {baseline}")
        paired_gain(code, errors[baseline], errors["personal"])
    print("Per-dial comparison with the operator's other videos by bandwidth")
    paired_gain(code, dial_errors["other videos"], dial_errors["personal"])
    print("Effort level 7, glances/s by increasing bandwidth", observed[video == 7].mean(axis=0))
    if args.refit:
        refit(table, observed, saved)


if __name__ == "__main__":
    main()
