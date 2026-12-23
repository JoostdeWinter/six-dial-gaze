"""Optional estimation from training recordings supplied by the researcher.

The caller separates training and evaluation videos before invoking this
module. All routines operate in memory. The two fitting functions need SciPy.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike

from dial_model import DIALS, SAMPLE_HZ, Coefficients, Matrix, Operator, predict


@dataclass(frozen=True)
class TrainingVideo:
    """One full-view stimulus with its synchronized group of dial labels.

    angles has shape (time, 6). labels has shape (observers, time), with
    values 1 through 6 in screen order and 0 for an unassigned sample.
    Supply velocity only for pairs of prequantized angle and velocity arrays.
    """

    angles: ArrayLike
    labels: ArrayLike
    velocity: ArrayLike | None = None

    def __post_init__(self) -> None:
        angles = np.asarray(self.angles, dtype=float)
        labels = np.asarray(self.labels)
        if angles.ndim != 2 or angles.shape[1] != DIALS or len(angles) == 0:
            raise ValueError("Expected full-view angles with six columns.")
        if not np.isfinite(angles).all():
            raise ValueError("All angles must be finite.")
        if labels.ndim != 2 or labels.shape[1] != len(angles) or len(labels) == 0:
            raise ValueError("Expected one time-aligned label sequence per observer.")
        if not np.isin(labels, np.arange(DIALS + 1)).all():
            raise ValueError("Use dial labels 1 to 6 or 0 for unassigned gaze.")
        if np.any((labels == 0).all(axis=1)):
            raise ValueError("Each recording needs at least one assigned sample.")
        object.__setattr__(self, "angles", angles)
        object.__setattr__(self, "labels", labels.astype(int))


def _glances(labels: np.ndarray) -> int:
    """Count the initial glance plus switches, ignoring gaps."""
    dials = labels[labels > 0]
    return 1 + np.count_nonzero(np.diff(dials))


def _transitions(labels: np.ndarray) -> Matrix:
    """Count transitions between uninterrupted visits of 100 ms or longer."""
    counts = np.zeros((DIALS, DIALS))
    for sequence in labels:
        starts = np.r_[0, np.flatnonzero(np.diff(sequence)) + 1]
        duration = np.diff(np.r_[starts, len(sequence)])
        visits = sequence[starts]
        dials = visits[(duration >= 5) & (visits > 0)] - 1
        # After dropping short visits and gaps, merge repeated labels.
        if len(dials):
            dials = dials[np.r_[True, np.diff(dials) != 0]]
            np.add.at(counts, (dials[:-1], dials[1:]), 1)
    return counts


def _neighbor_fraction(counts: Matrix) -> float:
    row, col = np.divmod(np.arange(DIALS), 3)
    steps = np.abs(row[:, None] - row) + np.abs(col[:, None] - col)
    if counts.sum() == 0:
        raise ValueError("At least one transition between qualifying visits is needed.")
    return counts[steps == 1].sum() / counts.sum()


def fit_shared(
    training: Sequence[TrainingVideo], *, centre: bool = True, distance: bool = True
) -> Coefficients:
    """Fit three to five shared coefficients to equal-duration training videos.

    Minimize pooled negative log likelihood subject to matching mean
    entry rate. With distance fitted, also match the neighboring switch fraction.
    """
    from scipy.optimize import minimize

    if not training or len({len(v.angles) for v in training}) != 1:
        raise ValueError("Supply one or more equal-duration training videos.")
    seconds = len(training[0].angles) / SAMPLE_HZ
    recordings = [row for video in training for row in video.labels]
    target_rate = np.mean([_glances(row) for row in recordings]) / seconds
    if distance:
        observed = sum(_transitions(video.labels) for video in training)
        target_neighbors = _neighbor_fraction(observed)
    # Omitted terms have zero weight throughout optimization.
    active = np.array([True, True, centre, True, distance])
    initial = np.array([1.2, 5.5, 0.20, -0.68, 2.3])
    bounds = np.array([(0.01, 5), (0.01, 20), (-3, 3), (-9, 2), (0, 10)])
    on_dial_pct = 100 * np.mean([np.mean(row > 0) for row in recordings])

    # The likelihood uses every assigned sample, even during brief visits.
    dial_numbers = np.arange(1, DIALS + 1)
    counts = [(v.labels[:, :, None] == dial_numbers).sum(axis=0) for v in training]
    assigned = sum(c.sum() for c in counts)

    def expand(values) -> Coefficients:
        full = np.zeros(5)
        full[active] = values
        return Coefficients(*full, on_dial_pct=on_dial_pct)

    @lru_cache(maxsize=8)
    def evaluate(values: tuple[float, ...]) -> tuple[float, np.ndarray]:
        weights = expand(values)
        loss = 0.0
        entries = 0.0
        pairs = np.zeros((DIALS, DIALS))
        for video, count in zip(training, counts):
            model = predict(video.angles, weights, velocity=video.velocity)
            loss -= np.sum(count * np.log(model.probability.clip(min=1e-14)))
            entries += model.entries.sum()
            # A visit starting in the final four frames cannot reach 100 ms.
            if distance:
                pairs += model.switches[:-4].sum(axis=0)
        residuals = [entries / (len(training) * seconds) - target_rate]
        if distance:
            residuals.append(_neighbor_fraction(pairs) - target_neighbors)
        return loss / assigned, np.array(residuals)

    solution = minimize(
        lambda values: evaluate(tuple(values))[0],
        x0=initial[active],
        method="SLSQP",
        bounds=bounds[active],
        constraints={"type": "eq", "fun": lambda values: evaluate(tuple(values))[1]},
        options={"ftol": 2e-10, "eps": 1e-5, "maxiter": 90},
    )
    residuals = evaluate(tuple(solution.x))[1]
    if not solution.success or np.max(np.abs(residuals)) > 1e-6:
        raise RuntimeError(f"Unable to match training constraints. {solution.message}")
    return expand(solution.x)


def _position_contrasts(person: Matrix, group: Matrix) -> tuple[float, float, float]:
    """Compute centre, right and bottom contrasts from average dial shares."""
    person = person.reshape(2, 3)
    group = group.reshape(2, 3)

    def compare(axis: int) -> Matrix:
        numerator = person.sum(axis=axis)
        denominator = group.sum(axis=axis)
        if np.any(numerator <= 0) or np.any(denominator <= 0):
            raise ValueError("Calibration requires positive time in every row and column.")
        return np.log(numerator / denominator)

    left, middle, right = compare(0)
    top, bottom = compare(1)
    return middle - (left + right) / 2, (right - left) / 2, (bottom - top) / 2


def calibrate(
    training: Sequence[TrainingVideo], rows: Sequence[int], weights: Coefficients
) -> Operator:
    """Estimate four personal values from three or more other recordings.

    For each video, rows gives the zero-based row of the same operator in
    that video's label matrix. The reference group includes the operator.
    """
    from scipy.interpolate import PchipInterpolator

    if len(training) < 3 or len(rows) != len(training):
        raise ValueError("Supply at least three videos and one row per video.")
    total = 0
    personal_shares = []
    group_shares = []
    for video, row in zip(training, rows):
        if not isinstance(row, (int, np.integer)) or not 0 <= row < len(video.labels):
            raise ValueError("Each row must refer to an observer in its video.")
        total += _glances(video.labels[row])
        counts = (video.labels[:, :, None] == np.arange(1, DIALS + 1)).sum(axis=1)
        shares = counts / counts.sum(axis=1, keepdims=True)
        personal_shares.append(shares[row])
        group_shares.append(shares.mean(axis=0))

    contrasts = _position_contrasts(
        np.mean(personal_shares, axis=0), np.mean(group_shares, axis=0)
    )
    # Estimate pace using shared position weights before adding contrasts.
    grid = np.linspace(-5, 3, 65)
    expected = []
    for pace in grid:
        candidate = replace(weights, pace=pace)
        visits = sum(
            predict(v.angles, candidate, velocity=v.velocity).entries.sum()
            for v in training
        )
        if expected and visits <= expected[-1]:
            break
        expected.append(visits)
    if len(expected) < 2 or not expected[0] <= total <= expected[-1]:
        raise ValueError("The observed glance count lies outside the calibration range.")
    interpolate = PchipInterpolator(expected, grid[: len(expected)])
    return Operator(float(interpolate(total)), *contrasts)
