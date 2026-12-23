"""Test fixed sensory assumptions one at a time on the seven 2018 test videos."""

import numpy as np

from dial_model import load_fold, load_stimulus, predict
from recordings import load_labels
from score import _winners


def evaluate():
    settings = [
        ("Published", {}),
        ("Delay 140 ms", {"delay_samples": 7}),
        ("Delay 220 ms", {"delay_samples": 11}),
        ("Projection 220 ms", {"projection_s": 0.22}),
        ("Projection 320 ms", {"projection_s": 0.32}),
        ("Scale 30 degrees", {"scale_deg": 30}),
        ("Scale 50 degrees", {"scale_deg": 50}),
    ]
    hits = np.zeros(len(settings))
    assigned = 0
    for video, labels in enumerate(load_labels(), 1):
        angle, velocity = load_stimulus(video)
        fit = load_fold(video)
        counts = (labels[:, :, None] == np.arange(1, 7)).sum(axis=0)
        assigned += counts.sum()
        for i, (_, parameters) in enumerate(settings):
            result = predict(angle, fit, velocity=velocity, **parameters)
            hits[i] += (_winners(result.probability) * counts).sum()
    accuracy = 100 * hits / assigned
    for (name, _), value in zip(settings, accuracy):
        print(f"{name:20} {value:7.3f}%  change {value - accuracy[0]:+.3f} pp")


if __name__ == "__main__":
    evaluate()
