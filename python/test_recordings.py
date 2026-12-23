"""Numerical checks of the 2018 recordings, assignments and predictions."""

import csv
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from dial_model import load_fold, load_stimulus, predict
from recordings import load_labels, load_recordings
from score import _winners, score_shared
from shared_limits import calibration_gain, shared_limits


class RecordingTests(unittest.TestCase):
    def test_shared_accuracy(self):
        labels = load_labels()
        self.assertEqual(sum(len(rows) for rows in labels), 595)
        self.assertEqual(sum(np.count_nonzero(rows) for rows in labels), 2_511_366)
        limits = shared_limits(labels)
        self.assertAlmostEqual(limits["best_common_pct"], 41.990773, places=5)
        self.assertAlmostEqual(limits["peer_plurality_pct"], 40.385007, places=5)
        scores = score_shared(labels)
        self.assertAlmostEqual(scores["individual_pct"], 39.15195289, places=6)
        self.assertAlmostEqual(scores["group_pct"], 73.35026455, places=6)

    def test_fly_through_example(self):
        rows = load_recordings(5)
        index = list(rows.codes).index(1)
        assert_array_equal(rows.labels[index, 892:895], [1, 2, 3])
        x = rows.xy[index, 892:895, 0]
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertGreater(x[2] - x[0], 1000)

    def test_operator_pairing(self):
        data = Path(__file__).resolve().parents[1] / "data"
        with (data / "pace_gain.csv").open(newline="", encoding="utf-8") as stream:
            expected = next(csv.DictReader(stream))
        gain = calibration_gain(data)
        self.assertEqual(gain["operators"], 86)
        self.assertEqual(gain["operators_improving"], 70)
        for key in ("shared_mae", "personal_mae", "reduction", "low", "high"):
            self.assertAlmostEqual(gain[key], float(expected[key]), places=6)

    def test_recorded_points_and_personalized_predictions(self):
        # The six square areas are wider than the circular dial faces.
        centres = [(x, y) for y in (211, 869) for x in (326, 960, 1595)]
        codes = set()
        points = bridged = hits = samples = 0
        for video in range(1, 8):
            rows = load_recordings(video)
            self.assertEqual(rows.xy.shape, (len(rows.codes), 4500, 2))
            self.assertEqual(len(rows.profiles), len(rows.codes))
            self.assertTrue(np.all(np.diff(rows.codes) > 0))
            codes.update(rows.codes)
            x, y = rows.xy[:, :, 0], rows.xy[:, :, 1]
            valid = np.isfinite(x)
            assert_array_equal(valid, np.isfinite(y))
            points += valid.sum()
            bridged += np.count_nonzero(~valid & (rows.labels > 0))

            # A missing marker can still have an interpolated dial assignment.
            # Compare the geometry only where both coordinates were recorded.
            geometric = np.zeros_like(rows.labels)
            for dial, (cx, cy) in enumerate(centres, 1):
                inside_x = (x > cx - 210) & (x <= cx + 210)
                inside_y = (y >= cy - 210) & (y < cy + 210)
                geometric[inside_x & inside_y] = dial
            assert_array_equal(geometric[valid], rows.labels[valid])

            # One complete trial per video keeps the regression test short.
            # Select by calibrated pace so that changing codes has no effect.
            index = np.argmax([p.pace for p in rows.profiles])
            angle, velocity = load_stimulus(video)
            result = predict(angle, load_fold(video), rows.profiles[index], velocity=velocity)
            labels = rows.labels[index]
            times = np.flatnonzero(labels)
            hits += _winners(result.probability)[times, labels[times] - 1].sum()
            samples += len(times)

        self.assertEqual(len(codes), 86)
        self.assertEqual(points, 2_629_579)
        self.assertEqual(bridged, 32_353)
        self.assertEqual(samples, 29_163)
        self.assertAlmostEqual(100 * hits / samples, 38.96032644, places=6)


if __name__ == "__main__":
    unittest.main()
