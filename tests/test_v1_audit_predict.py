import unittest

import numpy as np

from audit_helpers import energy_singleton_to_class
from v1_audit_predict import assign_unknown, fixed_groups, singleton_scores, unknown_partition


class PredictionBoundaryTests(unittest.TestCase):
    def test_rejected_adapt_sizes(self):
        for size in (0, 1, 2, 9, 10, 11):
            with self.subTest(size=size):
                windows = np.arange(size * 2, dtype=float).reshape(size, 2)
                labels, ids, groups, _ = unknown_partition(windows, 0.0, 0)
                self.assertEqual(len(labels), size)
                self.assertEqual(len(ids), min(10, size))
                result = assign_unknown(windows, np.array([[0.0, 1.0]]), labels, groups)
                self.assertEqual(result.shape, (1,))
                self.assertGreaterEqual(result[0], 100)

    def test_frozen_assignment_uses_adapt_mean(self):
        windows = np.array([[0.0], [2.0], [8.0]])
        prediction = assign_unknown(windows, np.array([[4.0], [5.0]]),
                                    np.array([0, 1, 2]), {0: 0, 1: 0, 2: 1})
        np.testing.assert_array_equal(prediction, [100, 101])

    def test_singleton_batch_matches_helper(self):
        windows = np.array([[0.1, 0.9], [0.8, 0.2]])
        source = np.array([[0.2, 0.8], [0.7, 0.3], [0.9, 0.1]])
        np.testing.assert_allclose(singleton_scores(windows, source),
                                   [energy_singleton_to_class(x, source) for x in windows])

    def test_exact_oracle_cut_even_with_ties(self):
        distances = np.ones((4, 4)) - np.eye(4)
        self.assertEqual(len(set(fixed_groups(list(range(4)), distances, 3).values())), 3)
