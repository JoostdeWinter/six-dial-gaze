"""Reproduce the 2018 shared prediction benchmarks and calibration comparison.

Run from the publication's Python folder. No refitting is required.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from dial_model import SAMPLE_HZ
from recordings import _labels, load_labels
from score import score_shared


def display_benchmarks(labels, data):
    """Pool correct dial choices across assigned samples in the 2018 recordings.

    The fixed choice uses the known bandwidth ranking over all 90 seconds.
    The model uses its original held-out coefficients and only the first
    60 seconds of each video, matching the duration of the second experiment.
    """
    videos = json.loads((data / "summary.json").read_text(encoding="utf-8"))["videos"]
    hits = assigned = 0
    for rows, video in zip(labels, videos, strict=True):
        # Bandwidths are in screen order. Dial labels begin at 1.
        dial = int(np.argmax(video["bw"])) + 1
        hits += np.count_nonzero(rows == dial)
        assigned += np.count_nonzero(rows)
    first_minute = [rows[:, :60 * SAMPLE_HZ] for rows in labels]
    return {
        "highest_bandwidth_90s_pct": 100 * hits / assigned,
        "shared_first_60s_pct": float(score_shared(first_minute)["individual_pct"]),
    }


def shared_limits(labels):
    """Retrospective best common choice and leave-one-operator-out plurality.

    Both scores pool assigned samples. The latter splits credit for ties.
    Neither rule is an autonomous prediction from the dial display.
    """
    total = best = peers = 0
    for video in labels:
        counts = (video[:, :, None] == np.arange(1, 7)).sum(axis=0)
        if (counts.sum(axis=1) < 2).any():
            raise ValueError("Peer comparison needs another assigned operator.")
        total += counts.sum()
        best += counts.max(axis=1).sum()
        # At a given instant all operators watching dial j have the same peers'
        # counts. Remove one vote for j and evaluate the resulting plurality.
        for j in range(6):
            others = counts.copy()
            others[:, j] -= 1
            wins = others == others.max(axis=1, keepdims=True)
            peers += (counts[:, j] * wins[:, j] / wins.sum(axis=1)).sum()
    return dict(assigned=int(total), best_common_pct=100 * best / total,
                peer_plurality_pct=100 * peers / total)


def calibration_gain(data, seed=81531):
    """Pool errors over recordings. Resample operators with all their videos."""
    videos = json.loads((data / "summary.json").read_text(encoding="utf-8"))["videos"]
    errors = defaultdict(list)
    for i, video in enumerate(videos, 1):
        records = json.loads((data / f"gaze-{i}.json").read_text(encoding="utf-8"))
        # Join by (video, operator). Check the correspondence independently
        # against the coded gaze stream before aggregating across videos.
        labels = {record["code"]: _labels(record["dial"]) for record in records}
        codes = video["pointCodes"]
        if len(set(codes)) != len(records) or set(codes) != set(labels):
            raise ValueError(f"Unmatched codes in video {i}")
        rows = video["points"][-1]["rows"]
        for code, (observed, shared, personal) in zip(codes, rows, strict=True):
            valid = labels[code][labels[code] != 0].astype(int)
            rate = (1 + np.count_nonzero(np.diff(valid))) / 90
            if abs(observed - rate) > 1e-6:
                raise ValueError(f"Entry rate mismatch in video {i} for operator {code}")
            errors[code].append([abs(observed - shared), abs(observed - personal)])

    sums = np.array([np.sum(errors[code], axis=0) for code in sorted(errors)])
    n = np.array([len(errors[code]) for code in sorted(errors)])
    gains = sums[:, 0] - sums[:, 1]
    k = len(n)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(k, np.full(k, 1 / k), size=5000)
    bootstrap = (weights @ gains) / (weights @ n)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    shared, personal = sums.sum(axis=0) / n.sum()
    return dict(shared_mae=shared, personal_mae=personal, reduction=shared - personal,
                low=low, high=high, operators_improving=int((gains > 0).sum()), operators=k)


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    labels = load_labels()
    print(json.dumps(display_benchmarks(labels, data), indent=2))
    print(json.dumps(shared_limits(labels), indent=2))
    print(json.dumps(calibration_gain(data), indent=2))
