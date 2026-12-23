"""Reproduce the 2024 window-condition predictions using the public stimuli."""

import csv
import json
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import numpy as np

from dial_model import (
    DIALS,
    SAMPLE_HZ,
    Coefficients,
    Matrix,
    _EXTRA_DISTANCE,
    _cues,
    load_fold,
    load_stimulus,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
SEEDS = (8161, 12889, 16033, 24691)
PATHS_PER_BATCH = 4098
COMPILER = (
    shutil.which("c++") or shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
)


@contextmanager
def compile_window():
    """Compile the C++17 simulation once, removing all build products on exit."""
    if COMPILER is None:
        raise RuntimeError("The window simulation requires a C++17 compiler.")
    with tempfile.TemporaryDirectory() as directory:
        executable = Path(directory) / "window.exe"
        source = ROOT / "window.cpp"
        if Path(COMPILER).stem == "cl":
            options = ["/nologo", "/std:c++17", "/O2", "/EHsc", source, f"/Fe:{executable}"]
        else:
            options = ["-std=c++17", "-O3", source, "-o", executable]
        subprocess.run([COMPILER, *options], cwd=directory, check=True)
        yield executable


def simulate(
    executable: Path,
    angles: Matrix,
    velocity: Matrix,
    weights: Coefficients,
    *,
    paths: int = PATHS_PER_BATCH,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[Matrix, Matrix]:
    """Estimate dial and entry probabilities using paths per seed.

    The first six paths start on successive dials, then repeat. Angles and
    velocities are the measured values returned by load_stimulus.
    """
    if paths < DIALS or paths % DIALS or not seeds:
        raise ValueError("Supply a positive multiple of six paths and at least one seed.")
    if angles.shape != velocity.shape or angles.shape != (len(angles), DIALS):
        raise ValueError("Expected matched angle and velocity arrays of shape (time, 6).")
    if len(angles) == 0 or not np.isfinite(angles).all() or not np.isfinite(velocity).all():
        raise ValueError("Supply finite display readings for at least one time step.")

    # Compute both possibilities. Each trajectory uses the history-dependent
    # pair only after both velocity windows have been visible on this visit.
    history = _cues(angles, velocity)
    speed_only = _cues(angles, velocity, history=False)
    cues = np.stack((*history, *speed_only), axis=2)
    stream = StringIO()
    print(len(angles), paths, len(seeds), file=stream)
    print(
        weights.motion, weights.threshold, weights.centre,
        weights.pace, weights.distance, file=stream
    )
    print(*seeds, file=stream)
    np.savetxt(stream, _EXTRA_DISTANCE)
    np.savetxt(stream, cues.reshape(len(angles), -1))
    result = subprocess.run(
        [executable], input=stream.getvalue(), text=True, stdout=subprocess.PIPE, check=True
    )
    counts = np.loadtxt(StringIO(result.stdout), ndmin=2)
    probabilities = counts / (paths * len(seeds))
    return probabilities[:, :DIALS], probabilities[:, DIALS:]


def bandwidth_means(
    executable: Path, paths: int = PATHS_PER_BATCH, seeds: tuple[int, ...] = SEEDS
) -> Matrix:
    """Return estimated time (%) and rate (Hz) in ascending bandwidth order."""
    metadata = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    results = []
    for index, video in enumerate(metadata["videos"]):
        angle, velocity = load_stimulus(index + 1)
        weights = load_fold(index + 1)
        steps = SAMPLE_HZ * 60
        probability, entries = simulate(
            executable,
            angle[:steps],
            velocity[:steps],
            weights,
            paths=paths,
            seeds=tuple(seed + index for seed in seeds),
        )
        time_pct = probability.mean(axis=0) * weights.on_dial_pct
        rate_hz = entries.mean(axis=0) * SAMPLE_HZ
        results.append(np.column_stack((time_pct, rate_hz))[np.argsort(video["bw"])])
    return np.mean(results, axis=0)


def published_means() -> Matrix:
    """Read the six reference rows for the shared window model."""
    with (DATA / "bandwidth.csv").open(encoding="utf-8", newline="") as stream:
        return np.array([
            [float(row["time_pct"]), float(row["rate_hz"])]
            for row in csv.DictReader(stream)
            if row["series"] == "predicted_window"
        ])


if __name__ == "__main__":
    with compile_window() as program:
        estimates = bandwidth_means(program)
    print("Time on dial (%) and glance rate (Hz), in order of increasing bandwidth")
    print(estimates)
    print("Total glances per second", estimates[:, 1].sum())
    print("Largest absolute differences from the table (pp, Hz)")
    print(np.abs(estimates - published_means()).max(axis=0))
