import unittest
import numpy as np

from nemere.core.baseAlgorithms import (
    norm_factor,
    min_max_scale,
    min_max_scale,
    sad,
    tril,
    tril_nan,
    ngrams,
    ecdf,
    generate_test_segments,
)
from nemere.inference.templates import DistanceCalculator


class TestBaseAlgorithms(unittest.TestCase):
    def test_norm_factor_methods(self):
        # Euclidean: domainSize = 2.0 -> 1 / (4 * 2.0) = 0.125
        self.assertAlmostEqual(norm_factor("euclidean", 4, (0.0, 2.0)), 0.125)
        # Canberra: dimensions = 4 -> 1 / 4 = 0.25
        self.assertAlmostEqual(norm_factor("canberra", 4, (0.0, 2.0)), 0.25)
        # Cosine: static 1.0 -> 1.0
        self.assertAlmostEqual(norm_factor("cosine", 4, (0.0, 2.0)), 1.0)
        # Correlation: static 2.0 -> 1 / 2.0 = 0.5
        self.assertAlmostEqual(norm_factor("correlation", 4, (0.0, 2.0)), 0.5)
        # Sqeuclidean: domainSize = 2.0 -> 1 / (4 * 2.0^2) = 1/16 = 0.0625
        self.assertAlmostEqual(norm_factor("sqeuclidean", 4, (0.0, 2.0)), 0.0625)

    def test_norm_factor_invalid_method(self):
        with self.assertRaises(AssertionError):
            norm_factor("invalid_metric", 4, (0.0, 2.0))

    def test_distance_calculator_delegates_norm_factor(self):
        # Verify DistanceCalculator.normFactor produces identical results to centralized normFactor
        for method in ["euclidean", "canberra", "cosine", "correlation", "sqeuclidean"]:
            self.assertEqual(
                DistanceCalculator.norm_factor(method, 8, (0.0, 1.0)),
                norm_factor(method, 8, (0.0, 1.0))
            )

    def test_min_max_scale_1d(self):
        data = [10.0, 20.0, 30.0, 40.0, 50.0]
        scaled = min_max_scale(data)
        np.testing.assert_allclose(scaled, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))

    def test_min_max_scale_custom_range(self):
        data = [0.0, 50.0, 100.0]
        scaled = min_max_scale(data, featureRange=(-1.0, 1.0))
        np.testing.assert_allclose(scaled, np.array([-1.0, 0.0, 1.0]))

    def test_min_max_scale_constant_input(self):
        data = [42.0, 42.0, 42.0]
        scaled = min_max_scale(data, featureRange=(0.0, 1.0))
        np.testing.assert_allclose(scaled, np.array([0.0, 0.0, 0.0]))

        scaled_custom = min_max_scale(data, featureRange=(2.0, 5.0))
        np.testing.assert_allclose(scaled_custom, np.array([2.0, 2.0, 2.0]))

    def test_min_max_scale_2d_with_axis(self):
        matrix = np.array([[10.0, 20.0], [30.0, 40.0]])
        # Axis 0 scaling: column-wise
        scaled_ax0 = min_max_scale(matrix, axis=0)
        np.testing.assert_allclose(scaled_ax0, np.array([[0.0, 0.0], [1.0, 1.0]]))

    def test_min_max_scale_invalid_range(self):
        with self.assertRaises(ValueError):
            min_max_scale([1, 2, 3], featureRange=(1.0, 0.0))

    def test_sad(self):
        v = np.array([1, 2, 3])
        u = np.array([4, 2, 0])
        # |1-4| + |2-2| + |3-0| = 3 + 0 + 3 = 6
        self.assertEqual(sad(v, u), 6)

        with self.assertRaises(ValueError):
            sad([1, 2], [1, 2, 3])

    def test_tril_and_trilnan(self):
        matrix = np.array([
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]
        ])
        t = tril(matrix)
        np.testing.assert_array_equal(t, np.array([4, 7, 8]))

        tnan = tril_nan(matrix)
        self.assertTrue(np.isnan(tnan[0, 0]))
        self.assertTrue(np.isnan(tnan[0, 1]))
        self.assertEqual(tnan[1, 0], 4)
        self.assertEqual(tnan[2, 0], 7)
        self.assertEqual(tnan[2, 1], 8)

    def test_ngrams(self):
        seq = [1, 2, 3, 4]
        res = list(ngrams(seq, 2))
        self.assertEqual(res, [[1, 2], [2, 3], [3, 4]])

    def test_ecdf(self):
        data = [1, 2, 2, 3, 4]
        x, y = ecdf(data, evenlySpaced=False)
        self.assertEqual(len(x), 4)  # uniques: 1, 2, 3, 4
        self.assertAlmostEqual(y[0], 0.2)  # 1/5
        self.assertAlmostEqual(y[1], 0.6)  # 3/5
        self.assertAlmostEqual(y[3], 1.0)  # 5/5

    def test_generate_test_segments(self):
        segs = generate_test_segments()
        self.assertEqual(len(segs), 9)


if __name__ == '__main__':
    unittest.main()
