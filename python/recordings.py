"""Read the coded 2018 gaze recordings and evaluate held-out profiles.

The coordinates are for display. Scoring uses the original dial assignments,
which can bridge brief gaps in the displayed coordinates. Neither stream
enters the model's prediction for the held-out video.
"""

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dial_model import DIALS, SAMPLE_HZ, Operator, load_fold, load_stimulus, predict
from score import _winners

_DATA = Path(__file__).resolve().parents[1] / "data"
_SAMPLES = 90 * SAMPLE_HZ


@dataclass(frozen=True)
class Recordings:
    """One video, with all arrays and profiles in the same row order.

    Match rows across videos by code. Some operators have missing videos.
    Coordinates are screen pixels from the upper left, with NaN for a gap.
    The dial label is 1–6 in screen order or 0 for no assignment.
    """

    codes: NDArray[np.int64]
    xy: NDArray[np.float32]  # [recording, time, x or y]
    labels: NDArray[np.uint8]  # [recording, time]
    profiles: tuple[Operator, ...]


def _read(video: int) -> list[dict]:
    if video not in range(1, 8):
        raise ValueError("The video must be in the range 1 to 7.")
    return json.loads((_DATA / f"gaze-{video}.json").read_text(encoding="utf-8"))


def _labels(encoded: str) -> NDArray[np.uint8]:
    """The high 13 bits mark the start of a run. The low three give the dial."""
    words = np.frombuffer(base64.b64decode(encoded, validate=True), dtype="<u2")
    starts = (words >> 3).astype(int)
    dials = (words & 7).astype(np.uint8)
    lengths = np.diff(np.append(starts, _SAMPLES))
    if not starts.size or starts[0] or np.any(lengths <= 0) or np.any(dials > DIALS):
        raise ValueError("Invalid run of dial assignments.")
    return np.repeat(dials, lengths)


def _coordinates(row: dict) -> NDArray[np.float32]:
    """Recover interleaved x and y differences, then restore exact exceptions."""
    stream = iter(base64.b64decode(row["xy"], validate=True))
    words = np.empty(2 * _SAMPLES, dtype=np.int32)
    try:
        for i in range(len(words)):
            value = next(stream)
            # A 255 introduces a two-byte, little-endian value.
            words[i] = value if value < 255 else next(stream) + 256 * next(stream)
    except StopIteration as exc:
        raise ValueError("Truncated gaze coordinate stream.") from exc
    if next(stream, None) is not None:
        raise ValueError("Unexpected trailing gaze coordinates.")

    # Zigzag coding interleaves nonnegative and negative increments.
    increments = (words >> 1) ^ -(words & 1)
    ticks = increments.reshape(-1, 2).cumsum(axis=0)
    xy = (ticks / 10).astype(np.float32)
    xy[ticks < 0] = np.nan
    for i, exact in row["exact"]:
        xy.flat[i] = exact
    return xy


def load_labels() -> list[NDArray[np.uint8]]:
    """Read the seven label matrices for score_shared() without decoding points."""
    return [
        np.stack([_labels(row["dial"]) for row in _read(video)]) for video in range(1, 8)
    ]


def load_recordings(video: int) -> Recordings:
    """Load one stimulus's observations and profiles calibrated on other videos."""
    rows = _read(video)
    weights = load_fold(video)
    # The replay stores the total centre coefficient. Operator accepts the
    # adjustment relative to the shared fit. Pace is already an absolute value.
    profiles = tuple(
        Operator(row["pace"], row["centre"] - weights.centre, row["right"], row["bottom"])
        for row in rows
    )
    return Recordings(
        codes=np.array([row["code"] for row in rows], dtype=np.int64),
        xy=np.stack([_coordinates(row) for row in rows]),
        labels=np.stack([_labels(row["dial"]) for row in rows]),
        profiles=profiles,
    )


def score_personalized() -> dict[str, float]:
    """Recompute 2018 individual and group accuracy, with fractional credit for ties."""
    hits = assigned = group_hits = instants = 0
    for video in range(1, 8):
        readings = load_recordings(video)
        weights = load_fold(video)
        angle, velocity = load_stimulus(video)
        pooled = np.zeros_like(angle)
        for profile, labels in zip(readings.profiles, readings.labels):
            probability = predict(angle, weights, profile, velocity=velocity).probability
            pooled += probability
            frames = np.flatnonzero(labels)
            hits += _winners(probability)[frames, labels[frames] - 1].sum()
            assigned += len(frames)

        counts = (readings.labels[:, :, None] == np.arange(1, DIALS + 1)).sum(axis=0)
        valid = counts.sum(axis=1) > 0
        mean = pooled / len(readings.codes)
        group_hits += (_winners(mean[valid]) * _winners(counts[valid])).sum()
        instants += valid.sum()
    return {
        "individual_pct": float(100 * hits / assigned),
        "group_pct": float(100 * group_hits / instants),
    }


if __name__ == "__main__":
    print(score_personalized())
