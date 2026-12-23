"""Reproduce the 2018 visit and destination diagnostics from the coded trials.

A visit begins with the first assigned sample or a change from the last
assigned dial. Unassigned samples are omitted, but elapsed time spans gaps.
A sensitivity analysis excludes visits shorter than 100 ms.
"""

import argparse

import numpy as np

from dial_model import DELAY, DIALS, SAMPLE_HZ, Operator, _decisions, load_fold, load_stimulus, predict
from recordings import load_recordings
from score import _winners


def _visits(row):
    """Time, dial, starting indices of visits within the valid sample stream."""
    t = np.flatnonzero(row)
    dial = row[t].astype(int) - 1
    starts = np.r_[0, np.flatnonzero(np.diff(dial)) + 1]
    return t, dial, starts


def _switches(row, minimum):
    """Filter uninterrupted runs first. Merge successive retained runs of the same dial."""
    start = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    duration = np.diff(np.r_[start, len(row)])
    t = start[(duration >= minimum) & (row[start] > 0)]
    dial = row[t].astype(int) - 1
    changes = np.flatnonzero(np.diff(dial)) + 1
    return t[changes], dial[changes - 1], dial[changes]


def _transition_counts(labels, minimum):
    counts = np.zeros((DIALS, DIALS), dtype=int)
    for row in labels:
        _, origin, target = _switches(row, minimum)
        np.add.at(counts, (origin, target), 1)
    return counts


def evaluate(choices_only=False):
    """Aggregate fractional top-choice credit, giving each scored sample equal weight."""
    trials = [load_recordings(v) for v in range(1, 8)]
    counts = {
        m: np.stack([_transition_counts(r.labels, m) for r in trials])
        for m in (1, 5)
    }
    # Number scored, fastest hits, shared hits, personalized hits.
    scores = np.zeros((4, 4))
    # For the auxiliary destination test add a training transition baseline.
    destination = {m: np.zeros(5) for m in counts}
    for video, trial in enumerate(trials, 1):
        angle, velocity = load_stimulus(video)
        fit = load_fold(video)
        speed = np.abs(velocity)
        history = {m: _winners(a.sum(axis=0) - a[video - 1]) for m, a in counts.items()}
        shared_choice = _winners(_decisions(angle, velocity, fit, Operator())[1])
        if not choices_only:
            shared = _winners(predict(angle, fit, velocity=velocity).probability)
            fastest = _winners(speed)

        for row, profile in zip(trial.labels, trial.profiles):
            # This diagnostic supplies *both* the switch instant and the
            # preceding dial. Ordinary gaze predictions use neither.
            personal_choice = _decisions(angle, velocity, fit, profile)[1]
            for minimum in counts:
                arrivals, origin, target = _switches(row, minimum)
                u = arrivals - DELAY
                assert np.all(u >= 0)
                alternatives = speed[u].copy()
                index = np.arange(len(arrivals))
                alternatives[index, origin] = -np.inf
                destination[minimum] += [
                    len(arrivals),
                    _winners(alternatives)[index, target].sum(),
                    shared_choice[u, origin, target].sum(),
                    _winners(personal_choice[u, origin])[index, target].sum(),
                    history[minimum][origin, target].sum(),
                ]

            if choices_only:
                continue
            t, dial, starts = _visits(row)
            visits = np.repeat(starts, np.diff(np.r_[starts, len(t)]))
            age = t - t[visits]
            personal = _winners(predict(angle, fit, profile, velocity=velocity).probability)
            hits = np.column_stack((
                np.ones(len(t)),
                fastest[np.maximum(0, t - DELAY), dial],
                shared[t, dial],
                personal[t, dial],
            ))
            late = (age >= SAMPLE_HZ // 2) & (age < SAMPLE_HZ)
            scores[0] += hits.sum(axis=0)
            scores[1] += hits[starts[1:]].sum(axis=0)
            scores[2] += hits[late & (visits > 0)].sum(axis=0)
            scores[3] += hits[late].sum(axis=0)

    if not choices_only:
        for name, result in zip(
            ("all", "switch", "500–999 ms after switch", "500–999 ms incl. initial visit"),
            scores,
        ):
            print(name, int(result[0]), "fastest / shared / personalized (%)", 100 * result[1:] / result[0])
    for m, result in destination.items():
        print(f"Known switch and origin, minimum {m} samples", int(result[0]),
              "fastest / shared / personalized / modal (%)", 100 * result[1:] / result[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices-only", action="store_true", help="Skip the full gaze propagation.")
    evaluate(parser.parse_args().choices_only)
