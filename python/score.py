"""Score held-out shared models with the dial labels for each video.

Each matrix groups the recordings of a single stimulus. Ordering participants
across videos is unnecessary for the pooled measures returned here.
"""
import csv
from pathlib import Path
from collections.abc import Sequence

import numpy as np

from dial_model import DIALS, SAMPLE_HZ, Coefficients, load_stimulus, predict
from fit import TrainingVideo, _neighbor_fraction, _transitions


def _winners(values):
    """Split credit evenly among all tied maxima."""
    ties = values >= values.max(axis=-1, keepdims=True) - 1e-12
    return ties / ties.sum(axis=-1, keepdims=True)


def _coefficients(rule: str) -> list[Coefficients]:
    path = Path(__file__).resolve().parents[1] / "data" / "parsimony-folds.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == rule]
    if [int(r["fold"]) for r in rows] != list(range(1, 8)):
        raise ValueError("Choose 3_base, 4_centre, 4_distance or 5_both.")
    keys = ("motion", "hold", "centre", "pace", "travel", "on_dial_pct")
    return [Coefficients(*(float(row[k]) for k in keys)) for row in rows]


def score_shared(labels: Sequence[np.ndarray], rule: str = "5_both") -> dict[str, float]:
    """Evaluate seven full-view videos, each with 3,000 or 4,500 samples.

    Order videos by stimulus number. In each matrix, rows are recordings
    and columns are 20 ms samples. Use 1–6 in screen order and 0 for gaps.
    """
    if len(labels) != 7:
        raise ValueError("Expected seven label matrices.")
    n = np.asarray(labels[0]).shape[-1]
    if n not in (3000, 4500):
        raise ValueError("Expected 60 or 90 seconds of gaze at 50 Hz.")
    hit = assigned = start_hit = starts = loss = 0.0
    time_errors, rate_errors, top_dial, neighbors = [], [], [], []
    for i, weights in enumerate(_coefficients(rule)):
        angle, velocity = load_stimulus(i + 1)
        video = TrainingVideo(angle[:n], labels[i], velocity[:n])
        result = predict(video.angles, weights, velocity=video.velocity)
        probability = result.probability
        credit = _winners(probability)
        counts = (video.labels[:, :, None] == np.arange(1, DIALS + 1)).sum(axis=0)
        hit += (credit * counts).sum()
        assigned += counts.sum()
        loss -= (np.log(probability.clip(min=1e-14)) * counts).sum()
        valid = counts.sum(axis=1) > 0
        if not valid.any():
            raise ValueError("A video needs at least one on-dial observation.")
        top_dial.append((credit[valid] * _winners(counts[valid])).sum(axis=1).mean())

        observed = _transitions(video.labels)
        predicted = result.switches[:-4].sum(axis=0)
        neighbors.append(abs(_neighbor_fraction(observed) - _neighbor_fraction(predicted)))
        for row in video.labels:
            frames = np.flatnonzero(row)
            dials = row[frames] - 1
            switches = np.flatnonzero(np.diff(dials)) + 1
            start_hit += credit[frames[switches], dials[switches]].sum()
            starts += len(switches)
            duration = 100 * np.bincount(dials, minlength=DIALS) / n
            entries = np.bincount(dials[np.r_[0, switches]], minlength=DIALS)
            time_errors.append(result.time_pct - duration)
            rate_errors.append(result.glance_rate_hz - entries * SAMPLE_HZ / n)

    return {
        "individual_pct": 100 * hit / assigned,
        "group_pct": 100 * np.mean(top_dial),
        "first_sample_pct": 100 * start_hit / starts,
        "log_loss": loss / assigned,
        "time_mae_pp": np.mean(np.abs(time_errors)),
        "rate_mae_hz": np.mean(np.abs(rate_errors)),
        "total_mae_hz": np.mean(np.abs(np.sum(rate_errors, axis=1))),
        "neighbour_mae_pp": 100 * np.mean(neighbors),
    }
