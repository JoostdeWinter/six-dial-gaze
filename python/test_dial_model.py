"""Synthetic checks and public replay tests. Run with python -m unittest -v."""

import json
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dial_model import (
    Coefficients,
    Operator,
    _cues,
    _measure,
    load_fold,
    load_stimulus,
    predict,
)
from fit import TrainingVideo, _glances, _position_contrasts, _transitions


def example() -> np.ndarray:
    """Four seconds of synthetic motion in screen order."""
    seconds = np.arange(200)[:, None] / 50
    frequency = np.array([0.3, 0.1, 0.5, 0.45, 0.2, 0.15])
    return 40 * np.sin(2 * np.pi * seconds * frequency)


class PredictionTests(unittest.TestCase):
    def test_symmetric_controls_and_first_possible_switch(self):
        # With all weights zero, each feasible target is equally likely.
        no_effects = Coefficients(0, 0, 0, 0, 0)
        result = predict(example(), no_effects)
        assert_allclose(result.probability, 1 / 6, atol=1e-14)
        self.assertEqual(result.switches[:9].sum(), 0)
        # At time 0.18 s all glances have readiness 0.2 and hazard 0.5.
        self.assertAlmostEqual(result.switches[9].sum(), 0.2 * 0.5)

    def test_probability_and_transition_accounting(self):
        result = predict(example(), load_fold(2), Operator(pace=-0.3, right=0.1))
        self.assertTrue(np.all(result.probability >= 0))
        assert_allclose(result.probability.sum(axis=1), 1, atol=1e-14)
        assert_array_equal(np.diagonal(result.switches, axis1=1, axis2=2), 0)
        assert_allclose(result.entries[1:], result.switches[1:].sum(axis=1))
        assert_allclose(
            np.diff(result.probability, axis=0),
            result.entries[1:] - result.switches[1:].sum(axis=2),
            atol=1e-14,
        )
        self.assertAlmostEqual(result.time_pct.sum(), result.on_dial_pct)
        self.assertAlmostEqual(result.glance_rate_hz.sum(), (1 + result.switches.sum()) / 4)

    def test_information_delay(self):
        baseline = example()
        altered = baseline.copy()
        altered[70:, 2] += 15
        first = predict(baseline, load_fold(1))
        second = predict(altered, load_fold(1))
        # Sample 70 can first affect the prediction at sample 79.
        assert_array_equal(first.probability[:79], second.probability[:79])
        self.assertGreater(np.max(abs(first.probability[79] - second.probability[79])), 0)

    def test_turn_away_halves_hold(self):
        # Both pointers end at +10 degrees with velocity +50 degrees/s.
        # Only the first was moving toward the threshold 180 ms earlier.
        angles = np.zeros((15, 6))
        angles[0, 0] = 15
        angles[0, 1] = 5
        angles[5, :2] = 10
        angles[9, :2] = 5
        angles[14, :2] = 10
        activity, hold = _cues(*_measure(angles))
        self.assertAlmostEqual(hold[-1, 0], hold[-1, 1] / 2)
        self.assertGreater(activity[-1, 0], activity[-1, 1])

    def test_time_conversion_has_no_effect_on_gaze(self):
        weights = load_fold(4)
        full = predict(example(), weights)
        reduced = predict(example(), replace(weights, on_dial_pct=80))
        assert_array_equal(full.probability, reduced.probability)
        self.assertAlmostEqual(reduced.time_pct.sum(), 80)

    def test_measured_inputs_bypass_quantization(self):
        raw = example()
        angle, velocity = _measure(raw)
        original = predict(raw, load_fold(7))
        measured = predict(angle, load_fold(7), velocity=velocity)
        assert_array_equal(original.probability, measured.probability)
        with self.assertRaises(ValueError):
            predict(angle, load_fold(7), velocity=velocity[:-1])

    def test_all_published_shared_fits(self):
        path = Path(__file__).resolve().parents[1] / "data" / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(summary["videos"]), 7)
        for number, video in enumerate(summary["videos"], start=1):
            with self.subTest(video=number):
                angle, velocity = load_stimulus(number)
                result = predict(angle, load_fold(number), velocity=velocity)
                self.assertEqual(result.probability.shape, (4500, 6))
                # Published tables sort dials by bandwidth. The model
                # operates in screen order and never receives bandwidth.
                order = np.argsort(video["bw"])
                for estimates, row in ((result.time_pct, 2), (result.glance_rate_hz, 3)):
                    actual = np.r_[estimates[order], estimates.sum()]
                    expected = video["means"][row]
                    assert_allclose(actual, expected, rtol=0, atol=5.1e-8)

    def test_invalid_inputs(self):
        for bad in (np.zeros((10, 5)), np.zeros((0, 6)), np.full((10, 6), np.nan)):
            with self.assertRaises(ValueError):
                predict(bad, load_fold(3))
        with self.assertRaises(ValueError):
            load_fold(8)


class TrainingTests(unittest.TestCase):
    def test_different_duration_rules(self):
        # A brief middle visit contributes to glance rate. Removing it
        # and the unassigned samples leaves one qualifying switch.
        labels = np.array([1] * 5 + [2, 0] + [1] * 5 + [4] * 5)
        self.assertEqual(_glances(labels), 4)
        transitions = _transitions(labels[None, :])
        self.assertEqual(transitions.sum(), 1)
        self.assertEqual(transitions[0, 3], 1)

    def test_equal_shares_produce_zero_adjustments(self):
        shares = np.full(6, 1 / 6)
        assert_allclose(_position_contrasts(shares, shares), 0)

    def test_calibration_alignment(self):
        with self.assertRaises(ValueError):
            TrainingVideo(example(), [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
