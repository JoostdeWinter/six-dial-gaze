"""Full-view, six-dial gaze prediction at 50 Hz.

Time runs down rows. Dials are ordered left to right across the top row,
then left to right across the bottom row. Angles are in degrees relative
to each dial's threshold, with clockwise rotation positive.
"""

import csv
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]
SAMPLE_HZ = 50
DIALS = 6
DELAY = 9  # 180 ms from a reading to the earliest response
VELOCITY_WINDOW = 5  # 100 ms
HISTORY_LAG = 9  # 180 ms between two velocity measurements

# Fixed two-row display. One distance unit is the mean horizontal spacing.
_CENTRES = np.array([(x, y) for y in (211, 869) for x in (326, 960, 1595)])
_SEPARATION = np.linalg.norm(_CENTRES[:, None] - _CENTRES[None, :], axis=2)
_EXTRA_DISTANCE = _SEPARATION / 634.5 - 1.0

# Age zero denotes a glance that began at the last update. For a switch
# now, one further 20 ms has passed. Readiness is 0.2 at 180 ms and
# reaches 1.0 at 260 ms. The last state collects all older glances.
_AGE_MS = (np.arange(13) + 1) * 1000 / SAMPLE_HZ
_READINESS = np.clip((_AGE_MS - 160) / 100, 0, 1)


@dataclass(frozen=True)
class Coefficients:
    """Five shared coefficients and one separate time conversion factor."""

    motion: float
    threshold: float
    centre: float
    pace: float
    distance: float
    on_dial_pct: float = 100.0  # Only used to report time per dial.


@dataclass(frozen=True)
class Operator:
    """Pace replaces the shared value. Position contrasts are additive."""

    pace: float | None = None
    centre: float = 0.0
    right: float = 0.0
    bottom: float = 0.0


@dataclass(frozen=True)
class Prediction:
    """Probabilities conditional on gaze being on one of the six dials."""

    probability: Matrix  # [time, dial]
    entries: Matrix  # [time, dial], including the first glance
    switches: Matrix  # [time, source, destination], excluding the first glance
    on_dial_pct: float

    @property
    def glance_rate_hz(self) -> Matrix:
        """Expected entries per second for each dial."""
        return self.entries.sum(axis=0) * SAMPLE_HZ / len(self.entries)

    @property
    def time_pct(self) -> Matrix:
        """Estimated percentage of the entire recording spent on each dial."""
        return self.on_dial_pct * self.probability.mean(axis=0)


def load_fold(held_out_video: int) -> Coefficients:
    """Read the shared fit that excluded the specified video in 2018."""
    table = Path(__file__).with_name("coefficients.csv")
    with table.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            if int(record.pop("held_out_video")) == held_out_video:
                return Coefficients(**{key: float(v) for key, v in record.items()})
    raise ValueError("The held-out video must be in the range 1 to 7.")


def load_stimulus(video: int) -> tuple[Matrix, Matrix]:
    """Read the publication's measured angle and velocity columns."""
    if video not in range(1, 8):
        raise ValueError("The video must be in the range 1 to 7.")
    table = Path(__file__).resolve().parents[1] / "data" / f"video-{video}.csv"
    readings = np.loadtxt(table, delimiter=",", skiprows=1, usecols=range(2 * DIALS))
    return readings[:, :DIALS], readings[:, DIALS:]


def _measure(angles: Matrix) -> tuple[Matrix, Matrix]:
    """Convert raw pointer positions to the model's sensor readings."""
    time = np.arange(len(angles))
    # Extend the first reading backward at onset. Displacement is measured
    # to 0.001 degree, then velocity is quantized to 5 degrees per second.
    earlier = angles[np.maximum(0, time - VELOCITY_WINDOW)]
    displacement = np.rint(1000 * (angles - earlier))
    steps = np.floor(np.abs(displacement) / 500 + 0.5)
    velocity = np.sign(displacement) * 5 * steps
    return np.floor(angles + 0.5), velocity


def _cues(
    angle: Matrix, velocity: Matrix, *, history: bool = True,
    reversal_factor: float = 0.5, projection_s: float = 0.27, scale_deg: float = 40.0,
) -> tuple[Matrix, Matrix]:
    """Compute activity Q and the hold cue H at each sensory sample."""
    speed = np.abs(velocity)

    # Before sufficient history exists, the change term and turn are zero.
    previous = velocity.copy()
    if history:
        previous[HISTORY_LAG:] = velocity[:-HISTORY_LAG]
    change = np.abs(velocity - previous)
    activity = np.log1p((speed + 0.5 * change) / 20)

    # Each column below belongs to the branch inspecting that dial.
    # Projection uses only measurements already available at this step.
    projected = angle + projection_s * velocity
    proximity = np.exp(-np.abs(projected) / scale_deg)
    crossing_time = np.full_like(angle, np.inf)
    np.divide(-projected, velocity, out=crossing_time, where=velocity != 0)
    timing = speed / (20 + speed) * np.exp(-0.5 * ((crossing_time - 0.4) / 0.4) ** 2)
    turn_away = (velocity * previous < 0) & (velocity * angle > 0)
    hold = (proximity + timing) / 2 * np.where(turn_away, reversal_factor, 1.0)
    return activity, hold


def _decisions(
    angles: Matrix, velocity: Matrix, weights: Coefficients, operator: Operator,
    *, reversal_factor: float = 0.5, projection_s: float = 0.27, scale_deg: float = 40.0,
) -> tuple[Matrix, Matrix]:
    """Return departure probabilities at full readiness and choice given exit."""
    activity, hold = _cues(
        angles, velocity, reversal_factor=reversal_factor,
        projection_s=projection_s, scale_deg=scale_deg,
    )
    pace = weights.pace if operator.pace is None else operator.pace
    relative = activity - activity.mean(axis=1, keepdims=True)
    stay_score = weights.threshold * hold + 0.5 * weights.motion * relative - pace
    leave = np.exp(-np.logaddexp(0.0, stay_score))

    # Scores have dimensions time × source × destination. Movement can
    # attract a glance peripherally. Only the source contributes its hold.
    row, column = np.divmod(np.arange(DIALS), 3)
    position = (
        (weights.centre + operator.centre) * (column == 1)
        + operator.right * (column - 1)
        + operator.bottom * (2 * row - 1)
    )
    attraction = weights.motion * activity + position
    travel_cost = weights.distance * np.exp(-activity)
    scores = attraction[:, None, :] - travel_cost[:, :, None] * _EXTRA_DISTANCE
    diagonal = np.arange(DIALS)
    scores[:, diagonal, diagonal] = -np.inf
    chances = np.exp(scores - scores.max(axis=2, keepdims=True))
    choice = chances / chances.sum(axis=2, keepdims=True)
    return leave, choice


def predict(
    angles: ArrayLike,
    weights: Coefficients,
    operator: Operator = Operator(),
    *,
    velocity: ArrayLike | None = None,
    reversal_factor: float = 0.5,
    delay_samples: int = DELAY,
    projection_s: float = 0.27,
    scale_deg: float = 40.0,
) -> Prediction:
    """Propagate the full distribution of gaze location and elapsed glance time.

    Supply a finite (T, 6) array of unwrapped, threshold-relative angles at
    50 Hz on a fully visible display. The first prediction is uniform. By default at
    sample t the most recent reading available to the model is from t - 9.

    If velocity is supplied, use the two arrays as already quantized readings
    in degrees and degrees per second, as returned by load_stimulus. In this
    case the caller is responsible for a causal velocity estimate.

    The remaining keywords support one-at-a-time sensitivity checks. The
    article uses the defaults. The separate velocity history lag and the
    minimum glance duration are kept fixed when the visual delay is varied.
    """
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != DIALS or len(angles) == 0:
        raise ValueError("Expected a nonempty array with six columns.")
    if not np.isfinite(angles).all():
        raise ValueError("All six dials must be visible and have finite angles.")
    if not isinstance(delay_samples, (int, np.integer)) or delay_samples < 0:
        raise ValueError("The delay must be a nonnegative integer number of samples.")
    if not 0 <= reversal_factor <= 1:
        raise ValueError("The fraction retained after reversal must lie in [0, 1].")
    if not (np.isfinite(projection_s) and projection_s >= 0 and np.isfinite(scale_deg) and scale_deg > 0):
        raise ValueError("Use a nonnegative projection time and a positive angular scale.")
    values = astuple(weights) + astuple(operator)
    if not all(np.isfinite(v) for v in values if v is not None):
        raise ValueError("Model coefficients and operator settings must be finite.")
    if not 0 <= weights.on_dial_pct <= 100:
        raise ValueError("The on-dial percentage must be between 0 and 100.")

    if velocity is None:
        angles, velocity = _measure(angles)
    else:
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != angles.shape or not np.isfinite(velocity).all():
            raise ValueError("Measured velocities must match the angles and be finite.")
    leave, choice = _decisions(
        angles, velocity, weights, operator, reversal_factor=reversal_factor,
        projection_s=projection_s, scale_deg=scale_deg,
    )
    probability = np.empty_like(angles)
    entries = np.zeros_like(angles)
    switches = np.zeros((len(angles), DIALS, DIALS))

    # At t=0 all probability belongs to newly started glances.
    mass = np.zeros((len(_READINESS), DIALS))
    mass[0] = probability[0] = entries[0] = 1 / DIALS
    for t in range(1, len(angles)):
        if t >= delay_samples:
            u = t - delay_samples
            leaving = mass * _READINESS[:, None] * leave[u]
            mass -= leaving
            switches[t] = leaving.sum(axis=0)[:, None] * choice[u]
            entries[t] = switches[t].sum(axis=0)

        # Surviving glances age one step. Newly arrived glances start at zero.
        mass[-1] += mass[-2]
        mass[1:-1] = mass[:-2]
        mass[0] = entries[t]
        probability[t] = mass.sum(axis=0)

    return Prediction(probability, entries, switches, weights.on_dial_pct)
