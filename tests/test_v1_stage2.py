import unittest
from unittest.mock import patch

import numpy as np

import ab_frozen as AF
import v1_stage2 as S


class Stage2RuleTests(unittest.TestCase):
    def test_constant_target_column_uses_unit_denominator(self):
        adapt = np.column_stack([np.full(20, 7.), np.r_[np.ones(10), np.full(10, 3.)]])
        labels = np.repeat([0, 1], 10)
        matrix = np.array([[.2, .8], [.8, .2]])
        info = dict(raw_vmap={'0': 0, '1': 1}, exp_t=.3)
        (center, divisor), audit = S.weighted_stats(adapt, matrix, labels, info, adapt.std(0))
        self.assertEqual(divisor[0], 1.)
        self.assertEqual(audit['constant_columns'], 1)
        self.assertIsNone(audit['fallback'])
        self.assertAlmostEqual(audit['effective_n'], 20.)
        np.testing.assert_allclose(center, [7., 2.])
        np.testing.assert_allclose(divisor, [1., 1.])

    def test_floor_positive_scale_and_equal_class_weight(self):
        adapt = np.column_stack([np.r_[np.zeros(10), np.full(30, 4.), 500.],
                                 np.r_[np.zeros(40), 500.]])
        labels = np.r_[np.repeat([0, 1], [10, 30]), 2]
        matrix = np.array([[.2, .8], [.8, .2], [.4, .6]])
        info = dict(raw_vmap={'0': 0, '1': 1}, exp_t=.3)
        (center, divisor), audit = S.weighted_stats(adapt, matrix, labels, info, adapt.std(0))
        np.testing.assert_allclose(center, [2., 0.])
        np.testing.assert_allclose(divisor, np.maximum([2., 0.], .1 * adapt.std(0)))
        self.assertEqual(audit['accepted_counts'], [10, 30])
        self.assertGreater(audit['clipped_columns'], 0)

    def test_fallback_before_using_insufficient_classes(self):
        adapt = np.arange(38.).reshape(19, 2)
        result, audit = S.weighted_stats(adapt, np.array([[.1, .5], [.5, .1]]),
                                        np.repeat([0, 1], [9, 10]),
                                        dict(raw_vmap={'0': 0, '1': 1}, exp_t=.3), adapt.std(0))
        self.assertIsNone(result)
        self.assertEqual(audit['accepted_counts'], [9, 10])

    def test_transforms_share_source_and_use_registered_target_centers(self):
        rng = np.random.default_rng(20)
        xs, xa, xe = (rng.normal(size=(12, 3)) + offset for offset in (0, 3, 4))
        raw = dict(Xs=xs, Xa=xa, Xe=xe, known=[0, 1], lab=np.ones(12, bool), ys=np.repeat([0, 1], 6))
        standard = dict(raw, Xs=(xs-xs.mean(0))/xs.std(0),
                        Xa=(xa-xa.mean(0))/xa.std(0), Xe=(xe-xa.mean(0))/xa.std(0))
        writes, weights_calls = [], []

        def capture(classes, adapt, evaluation, known, rho, seed):
            writes.append((classes, adapt, evaluation))
            return {}, None, None, None

        def weighted(*args):
            weights_calls.append(args)
            return (np.ones(3), np.full(3, 2.)), {'fallback': None}

        with patch.object(S, 'cluster', side_effect=capture), patch.object(S, 'source_scale', return_value=(.1, [])), \
             patch.object(S, 'weighted_stats', side_effect=weighted):
            result = S.predict(raw, standard, 0)
        self.assertEqual(set(result), set(S.METHODS))
        self.assertEqual(len(writes), 4)
        self.assertEqual(len(weights_calls), 1)
        self.assertTrue(all(parts[0] is writes[0][0] for parts in writes))
        np.testing.assert_allclose(writes[1][2], AF.norm((xe-xa.mean(0))/xs.std(0)))
        np.testing.assert_allclose(writes[2][2], AF.norm((xe-xs.mean(0))/xs.std(0)))
        np.testing.assert_allclose(writes[3][2], AF.norm((xe-1.)/2.))
