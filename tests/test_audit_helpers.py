import unittest
import numpy as np
from audit_helpers import energy_singleton_to_class, l2_normalize, assert_unit_sphere, assert_msp_non_degenerate


class AuditHelperTests(unittest.TestCase):
    def test_singleton_energy_matches_general_v_statistic(self):
        x = np.array([0.2, 0.8])
        q = np.array([[1., 0.], [0., 1.], [0.7, 0.7]])
        cross = np.linalg.norm(q - x[None, :], axis=1).mean()
        qq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2).mean()
        expected = 2 * cross - qq
        self.assertAlmostEqual(energy_singleton_to_class(x, q), expected, places=12)

    def test_l2_and_unit_sphere_guard(self):
        x = l2_normalize(np.array([[3., 4.], [5., 12.]]))
        assert_unit_sphere(x)

    def test_msp_guard_accepts_non_degenerate_probabilities(self):
        p = np.array([[.8, .2], [.7, .3], [.6, .4], [.9, .1]])
        result = assert_msp_non_degenerate(p)
        self.assertGreater(result["msp_std"], 0)

    def test_msp_guard_rejects_uniform_probabilities(self):
        with self.assertRaises(AssertionError):
            assert_msp_non_degenerate(np.full((8, 2), .5))

    def test_singleton_energy_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            energy_singleton_to_class(np.array([1., 2.]), np.empty((0, 2)))


if __name__ == "__main__":
    unittest.main()
