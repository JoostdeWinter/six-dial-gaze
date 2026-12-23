"""Public checks of the gaze-contingent simulation. Requires a C++17 compiler."""

import unittest
from contextlib import ExitStack

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from dial_model import load_fold, load_stimulus
from window import COMPILER, bandwidth_means, compile_window, published_means, simulate


@unittest.skipUnless(COMPILER, "A C++17 compiler is required for the window checks.")
class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        resources = ExitStack()
        cls.addClassCleanup(resources.close)
        cls.program = resources.enter_context(compile_window())

    def test_six_paths_and_hidden_motion(self):
        angles, velocity = load_stimulus(1)
        angles, velocity = angles[:120], velocity[:120]

        def six_paths():
            return simulate(
                self.program, angles, velocity, load_fold(1), paths=6, seeds=(8161,)
            )

        watching, arrivals = six_paths()
        assert_allclose(watching.sum(axis=1), 1)
        assert_allclose(arrivals[0], 1 / 6)
        assert_array_equal(arrivals[1:9], 0)
        # Regression check for the first four changes in the six seeded paths.
        assert_array_equal(
            np.argwhere(arrivals)[6:10], [[11, 0], [12, 1], [12, 5], [18, 4]]
        )

        # At this sample no path can see the chosen dial. Its reading must
        # neither change the current decision nor be stored for a later one.
        sample, dial = np.argwhere(watching == 0)[0]
        angles[sample, dial] += 60
        velocity[sample, dial] += 150
        hidden_watching, hidden_arrivals = six_paths()
        assert_array_equal(hidden_watching, watching)
        assert_array_equal(hidden_arrivals, arrivals)

    def test_bandwidth_summary(self):
        # A reduced run keeps the quick check fast. Monte Carlo differences
        # of up to 0.5 percentage point and 0.01 Hz are allowed per dial.
        estimates = bandwidth_means(self.program, paths=600, seeds=(8161,))
        reference = published_means()
        self.assertEqual(estimates.shape, (6, 2))
        assert_allclose(estimates[:, 0], reference[:, 0], atol=0.5, rtol=0)
        assert_allclose(estimates[:, 1], reference[:, 1], atol=0.01, rtol=0)


if __name__ == "__main__":
    unittest.main()
