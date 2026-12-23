"""Sensitivity of the 0.48 Hz near-miss result to the retained crossing cue.

Run from the repository root with python python/reversal.py. Each fold uses
the published shared coefficients for that fold throughout. Training uses
all assigned samples on six videos. Event times enter only the evaluation.
"""
import json
from pathlib import Path

import numpy as np

from dial_model import SAMPLE_HZ, load_fold, load_stimulus, predict
from recordings import load_labels


GRID = np.arange(11) / 10
OFFSET = round(0.4 * SAMPLE_HZ)


def crossing_ms(curve):
    """First downward passage through 40% after the event, by interpolation."""
    after = np.asarray(curve)[len(curve) // 2:]
    i = np.flatnonzero((after[:-1] >= 40) & (after[1:] < 40))[0]
    fraction = (after[i] - 40) / (after[i] - after[i + 1])
    return (i + fraction) * 1000 / SAMPLE_HZ


def main():
    source = Path(__file__).resolve().parents[1] / "data" / "summary.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    videos = summary["videos"]
    signals = [load_stimulus(i + 1) for i in range(len(videos))]
    counts = [
        (labels[:, :, None] == np.arange(1, 7)).sum(axis=0)
        for labels in load_labels()
    ]
    observed = []
    predictions = {"0.0": [], "0.5": [], "1.0": [], "fitted": []}

    for held, video in enumerate(videos):
        weights = load_fold(held + 1)

        def probability(index, factor):
            angle, velocity = signals[index]
            return predict(
                angle, weights, velocity=velocity, reversal_factor=factor
            ).probability

        # A count in a time-by-dial cell weights that many log probabilities.
        loss = np.zeros(len(GRID))
        for index, frequency in enumerate(counts):
            if index == held:
                continue
            for k, factor in enumerate(GRID):
                loss[k] -= np.sum(frequency * np.log(probability(index, factor)))
        selected = GRID[loss.argmin()]
        print(f"Excluded video {held + 1}, retained fraction {selected:.1f}")

        frames = np.asarray(video["turns"]) + OFFSET
        dial = video["bw"].index(0.48)
        n = counts[held][frames]
        observed.extend(100 * n[:, dial] / n.sum(axis=1))
        estimates = {
            factor: 100 * probability(held, factor)[frames, dial]
            for factor in sorted({0.0, 0.5, 1.0, selected})
        }
        for name, values in predictions.items():
            factor = selected if name == "fitted" else float(name)
            values.extend(estimates[factor])

    actual = np.asarray(observed)
    print(f"At +400 ms, {len(actual)} near misses, observed mean {actual.mean():.3f}%")
    for name, values in predictions.items():
        error = np.mean(np.abs(actual - values))
        print(f"{name:>6}  mean {np.mean(values):.3f}%  event MAE {error:.3f} pp")

    # The figure contains event-averaged percentages at 20 ms intervals.
    traces = np.array(summary["events"]["near_miss"]["trace"]).T
    names = ("observed", "shared", "personalized", "personalized without reduction")
    for name, curve in zip(names, traces):
        print(f"Time to 40%, {name}: {crossing_ms(curve):.1f} ms")


if __name__ == "__main__":
    main()
