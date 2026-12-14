import unittest

import numpy as np
from scipy.stats import gaussian_kde

from utils.score_map import (
    combine_regions,
    get_score_map,
    get_score_map_penalty,
    log_density,
    probabilities,
    sample_pcd_from_score_map,
    stability_weights,
)


class ScoreMapTest(unittest.TestCase):
    def test_full_rank_matches_scipy(self):
        rng = np.random.default_rng(42)
        p = rng.normal(size=(20, 3))
        w = rng.random(20)
        expected = gaussian_kde(p.T, bw_method=0.3, weights=w).logpdf(p.T)
        np.testing.assert_allclose(log_density(p, p, 0.3, w), expected, atol=1e-12)

    def test_degenerate_clouds(self):
        square = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1.0]])
        for p in [square, square[:2], square[:1], np.ones((5, 3)), square * [1, 0, 1]]:
            s, d = get_score_map(p, 9)
            self.assertTrue(np.isfinite(d).all())
            self.assertEqual(s.max(), 1)
            self.assertAlmostEqual(probabilities(s).sum(), 1)
            np.testing.assert_array_equal(s[:, :, 0], s[:, :, -1])
            np.testing.assert_array_equal(
                sample_pcd_from_score_map(s, p, d, 9)[:, 2], 1
            )

    def test_fixed_height_and_permutation(self):
        p = np.random.default_rng(0).random((14, 3))
        p[:, 2] = 1.09382
        w = stability_weights(np.linspace(0, 0.1, len(p)))
        a = log_density(p, p, weights=w)
        b = log_density(p[::-1], p, weights=w[::-1])
        np.testing.assert_allclose(a, b, atol=1e-12)
        p[0, 2] += 1e-12
        np.testing.assert_allclose(a, log_density(p, p, weights=w), atol=1e-10)

    def test_weight_direction_and_zero_mass(self):
        p = [[0, 0, 0], [1, 0, 0]]
        a, b = log_density(p, p, weights=stability_weights([0, 0.1]))
        self.assertGreater(a, b)
        np.testing.assert_allclose(
            log_density(p, p, weights=[1, 0]), log_density(p[:1], p)
        )
        np.testing.assert_allclose(probabilities([1e308, 1e308]), [0.5, 0.5])
        for bad in ([0, 0], [1, -1], [np.nan, 1], [np.inf, 1], [1], []):
            with self.assertRaises(ValueError):
                log_density(p, p, weights=bad)

    def test_common_grid_and_signed_penalty(self):
        p = [[0, 0, 0], [1, 1, 1]]
        s, _ = get_score_map([[0.5, 0, 1]], 5, grid_pcd=p)
        penalty, _ = get_score_map_penalty([[0.5, 0, 1]], 5, penalty=-1, grid_pcd=p)
        self.assertEqual(s[2, 0, 4], 1)
        np.testing.assert_array_equal(s, -penalty)
        with self.assertRaises(ValueError):
            probabilities(penalty)
        with self.assertRaises(ValueError):
            sample_pcd_from_score_map(s, p, s, 4)
        np.testing.assert_array_equal(
            sample_pcd_from_score_map(s, p, s, 5, 1), [[0.5, 0, 1]]
        )

    def test_semantic_regions_use_physical_coordinates(self):
        p = np.array([[0, 0, 1], [1, 1, 1]])
        s = np.ones((3, 3, 3))
        combined = combine_regions(s, p, [[0, 0, 0]], [[1, 1, 0]])
        self.assertAlmostEqual(combined.sum(), 1)
        self.assertEqual(combined[2, 2, 2], 0)
        self.assertAlmostEqual(combined[0, 0, 2], 10 * combined[1, 1, 2])
        with self.assertRaises(ValueError):
            combine_regions(s, p, None, p)

    def test_sub_ulp_grid_spacing(self):
        p = [[0, 0, 1.0], [1, 1, 1.0 + 1e-15]]
        s, _ = get_score_map(p)
        self.assertEqual(s.shape, (30, 30, 30))
        self.assertTrue(np.isfinite(s).all())

    def test_underflow_and_bad_inputs(self):
        s, _ = get_score_map([[0, 0, 0]], 3, grid_pcd=[[1, 1, 1], [2, 2, 2]])
        self.assertEqual(s[0, 0, 0], 1)
        for p in ([], [[1, 2]], [[0, 0, np.nan]]):
            with self.assertRaises(ValueError):
                get_score_map(p)
        for h in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                get_score_map([[0, 0, 0]], bandwidth=h)
