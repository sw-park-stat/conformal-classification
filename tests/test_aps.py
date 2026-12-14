"""Independent checks of the integral, including ties and degenerate slopes."""

import unittest

import numpy as np

from src.aps import exact_aps_inclusion_probabilities as integrate
from src.experiment import draw_trial, evaluate, offsets


def direct(cal, a, b, alpha):
    """Recount all comparisons at every interval midpoint, for small inputs."""
    inside = [(c - x) / v for c, x, v in zip(cal, a, b) if v > 0 and x < c < x + v]
    edges = sorted([0, 1, *inside])
    total = np.zeros(2)
    for lo, hi in zip(edges, edges[1:]):
        if lo == hi:
            continue
        scores = a + b * (lo + hi) / 2
        greater = (cal > scores).sum()
        equal = (cal == scores).sum()
        cv = (cal <= scores).sum() < (1 - alpha) * (len(cal) + 1)
        cc = np.clip((greater + equal + 1 - alpha * (len(cal) + 1)) / (1 + equal), 0, 1)
        total += (hi - lo) * np.array([cv, cc])
    return total


class Checks(unittest.TestCase):
    def test_order_statistic(self):
        # ceil(.9 * 201) = 181, using one-based order statistics.
        cal = np.arange(1, 201) / 200
        cv, cc = integrate(cal, np.zeros(200), np.ones(200), .1)
        self.assertAlmostEqual(cv, 181 / 200)
        self.assertAlmostEqual(cc, (.1 * 180 + .9 * 181) / 200)

    def test_fixed_ties(self):
        # Scores tie for all u. The CC decision depends solely on tau.
        cv, cc = integrate([.4]*4, [.4]*4, [0]*4, .25)
        self.assertEqual(cv, 0)
        self.assertAlmostEqual(cc, .75)

    def test_interval_enumeration(self):
        rng = np.random.default_rng(7)
        for n in (1, 4, 13):
            for alpha in (0, .1, .25, .5, 1):
                for _ in range(12):
                    cal, a, b = rng.integers(0, 9, size=(3, n)) / 8
                    np.testing.assert_allclose(integrate(cal, a, b, alpha),
                                               direct(cal, a, b, alpha), atol=1e-12)

    def test_reject_bad_inputs(self):
        for slope in ([-1], [np.nan], [1, 2], []):
            with self.assertRaises(ValueError):
                integrate([.5], [.2], slope, .1)

    def test_rank_ties(self):
        np.testing.assert_allclose(offsets(np.array([[.2, .4, .4]])), [[.8, 0, .4]])

    def test_direct_and_integrated_cv(self):
        trial = draw_trial(0)
        discrete, prob = evaluate(trial, 5)["CV+"]
        np.testing.assert_array_equal(discrete, trial.u_test[:, None] < prob)
        self.assertTrue(np.array_equal(trial.x, draw_trial(0).x))
        self.assertFalse(np.array_equal(trial.x, draw_trial(1).x))
