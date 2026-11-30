import unittest

import helpers_synth as H          # noqa: F401  (path setup)
import numpy as np

import da_common as DC


class TestETF(unittest.TestCase):
    def test_cosine_and_norm(self):
        for K in (3, 5):
            E = DC.make_etf(K, 128, 0).astype(np.float64)
            self.assertEqual(E.shape, (K, 128))
            self.assertTrue(np.allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-6))
            G = E @ E.T
            off = G[~np.eye(K, dtype=bool)]
            self.assertTrue(np.allclose(off, -1.0 / (K - 1), atol=1e-6), off)

    def test_deterministic(self):
        self.assertTrue(np.array_equal(DC.make_etf(5, 128, 0), DC.make_etf(5, 128, 0)))


def skewed(n=240, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.uniform(-0.2, 0.2, (n, 3))
    S[:, 0] += 0.7
    return S


class TestAssign(unittest.TestCase):
    def test_1_row_sums(self):
        for S in (skewed(), np.random.default_rng(1).uniform(-1, 1, (50, 3))):
            r = DC.relaxed_balanced_assign(S)
            self.assertTrue(np.allclose(r['Q'].sum(1), 1.0 / len(S), atol=1e-9))
            self.assertAlmostEqual(float(r['c'].sum()), 1.0, places=9)

    def test_2_column_floor(self):
        r = DC.relaxed_balanced_assign(skewed())
        self.assertTrue((r['c'] >= 0.1 - 1e-6).all(), r['c'])

    def test_3_skewed_floor_active(self):
        S = np.zeros((300, 3)); S[:, 0] = 0.9
        S += np.random.default_rng(0).uniform(-0.01, 0.01, S.shape)
        r = DC.relaxed_balanced_assign(S)
        self.assertTrue(np.allclose(r['c'], [0.8, 0.1, 0.1], atol=1e-3), r['c'])

    def test_4_strict_balance_limit(self):
        r = DC.relaxed_balanced_assign(skewed(), rho=1e6, floor=0.0)
        self.assertTrue(np.allclose(r['c'], 1 / 3, atol=1e-3), r['c'])

    def test_5_optimality(self):
        S = skewed(120, 3)
        r = DC.relaxed_balanced_assign(S, floor=0.0)
        Q, n = r['Q'], len(S)
        base = DC.assign_objective(Q, S)
        rng = np.random.default_rng(0)
        for _ in range(300):
            Qp = Q * np.exp(0.02 * rng.standard_normal(Q.shape))
            Qp = Qp / Qp.sum(1, keepdims=True) / n                    # stay feasible: row sums 1/n
            self.assertGreaterEqual(DC.assign_objective(Qp, S), base - 1e-9)

    def test_6_iterations(self):
        for S in (skewed(), np.random.default_rng(2).uniform(-1, 1, (80, 3))):
            self.assertLessEqual(DC.relaxed_balanced_assign(S)['iters'], 200)

    def test_7_nan_raises(self):
        S = skewed(); S[3, 1] = np.nan
        with self.assertRaises(FloatingPointError):
            DC.relaxed_balanced_assign(S)
        S = skewed(); S[0, 0] = np.inf
        with self.assertRaises(FloatingPointError):
            DC.relaxed_balanced_assign(S)

    def test_floor_precheck_and_weights(self):
        with self.assertRaises(ValueError):
            DC.relaxed_balanced_assign(skewed(), floor=0.4)
        r = DC.relaxed_balanced_assign(skewed())
        self.assertAlmostEqual(float(r['w'].mean()), 1.0, places=9)
        self.assertTrue(np.allclose(r['q'].sum(1), 1.0))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class TestGate(unittest.TestCase):
    def _two_installations(self, n=8):
        rng = np.random.default_rng(0)
        z, y, g = [], [], []
        for c in (0, 1):
            for gi, base in enumerate(([1, 0, 0, 0], [0, 1, 0, 0]) if c == 0 else ([0, 0, 1, 0], [0, 0, 0, 1])):
                for _ in range(n):
                    z.append(unit(np.array(base, float) + 0.05 * rng.standard_normal(4))); y.append(c); g.append(f'c{c}i{gi}')
        return np.array(z), np.array(y), np.array(g)

    def test_loio_excludes_same_installation(self):
        z, y, g = self._two_installations()
        r = DC.loio_calibrate(z, y, g, 2)
        # the other installation of the same class is orthogonal, so every score is low; same-installation refs would give ~1
        self.assertTrue((r['scores'] < 0.3).all(), r['scores'].max())
        self.assertEqual((r['n_used'], r['n_excluded']), (32, 0))

    def test_single_installation_class_excluded_and_counted(self):
        z, y, g = self._two_installations()
        g = g.copy(); g[y == 1] = 'only'
        r = DC.loio_calibrate(z, y, g, 2, min_windows=16)
        self.assertEqual((r['n_used'], r['n_excluded']), (16, 16))
        self.assertFalse(r['used'][y == 1].any())

    def test_too_few_calibration_windows_raises(self):
        z, y, g = self._two_installations(n=4)       # 16 windows
        g = g.copy(); g[y == 1] = 'only'
        with self.assertRaises(RuntimeError):
            DC.loio_calibrate(z, y, g, 2, min_windows=16)

    def test_quantile_thresholds(self):
        s = np.arange(101) / 100.0
        t_hi, t_lo = DC.gate_thresholds(s, 0.10, 0.02)
        self.assertAlmostEqual(t_hi, 0.10); self.assertAlmostEqual(t_lo, 0.02)
        with self.assertRaises(ValueError):
            DC.gate_thresholds(s, 0.01, 0.05)

    def test_scores_use_class_centre(self):
        mu = DC.class_centers(np.array([[1, 0], [1, 0.1], [0, 1.0], [0.1, 1]]), np.array([0, 0, 1, 1]), 2)
        s, a = DC.gate_scores(np.array([[1, 0.0], [0, 1.0], [1, 1.0]]), mu)
        self.assertEqual(a.tolist()[:2], [0, 1]); self.assertGreater(s[0], 0.99)
        self.assertAlmostEqual(float(s[2]), np.sqrt(0.5), delta=0.1)

    def test_group_boundaries(self):
        t_hi, t_lo = 0.8, 0.5
        s_w = np.array([0.8, 0.7999, 0.5, 0.4999, 0.6, 0.4])
        s_s = np.array([0.9, 0.9, 0.4, 0.4, 0.9, 0.5])
        a = np.zeros(6, int)
        g = DC.assign_groups(s_w, a, s_s, a, t_hi, t_lo)
        # s_w >= t_hi -> known (boundary included); s_w < t_lo and s_s < t_lo -> unknown (boundaries excluded)
        self.assertEqual(g.tolist(), [DC.GROUP_KNOWN, DC.GROUP_UNCERTAIN, DC.GROUP_UNCERTAIN, DC.GROUP_UNKNOWN,
                                      DC.GROUP_UNCERTAIN, DC.GROUP_UNCERTAIN])

    def test_strong_view_disagreement_demotes(self):
        s = np.array([0.95, 0.95])
        g = DC.assign_groups(s, np.array([0, 0]), s, np.array([0, 1]), 0.8, 0.5)
        self.assertEqual(g.tolist(), [DC.GROUP_KNOWN, DC.GROUP_UNCERTAIN])
        # unknown also needs the strong view below t_lo
        g = DC.assign_groups(np.array([0.3, 0.3]), np.zeros(2, int), np.array([0.3, 0.9]), np.zeros(2, int), 0.8, 0.5)
        self.assertEqual(g.tolist(), [DC.GROUP_UNKNOWN, DC.GROUP_UNCERTAIN])

    def test_kappa_table(self):
        self.assertEqual(DC.KAPPA_BY_GROUP.tolist(), [1.0, 0.625, 0.25])


class TestKmeansUnknown(unittest.TestCase):
    def test_deterministic_and_shapes(self):
        rng = np.random.default_rng(0)
        Fa = np.concatenate([rng.standard_normal((20, 8)) + 5 * np.eye(8)[i] for i in range(3)])
        Fe = rng.standard_normal((15, 8)) + 5 * np.eye(8)[1]
        l1, i1 = DC.kmeans_unknown(Fa, Fe, 3, 7)
        l2, i2 = DC.kmeans_unknown(Fa, Fe, 3, 7)
        self.assertTrue(np.array_equal(l1, l2)); self.assertEqual(i1['centers'], i2['centers'])
        self.assertEqual(len(l1), 15); self.assertEqual(i1['status'], 'ok'); self.assertEqual(len(np.unique(l1)), 1)

    def test_fewer_than_three_rejected(self):
        l, info = DC.kmeans_unknown(np.ones((2, 4)), np.ones((5, 4)), 3, 0)
        self.assertTrue(info['status'].startswith('insufficient'))
        self.assertEqual(l.tolist(), [0] * 5)
        l, info = DC.kmeans_unknown(np.zeros((0, 4)), np.zeros((0, 4)), 3, 0)
        self.assertEqual(len(l), 0)


class TestPseudoAndSelection(unittest.TestCase):
    def test_builder_uses_train_rows_only(self):
        import tempfile, os
        with H.TempDir() as td:
            p = os.path.join(td, 'train_only.npz')
            H.make_split(p, with_val=False)                       # no X_val, no val_* at all
            with np.load(p) as dz:
                d = {k: dz[k] for k in dz.files}
            self.assertNotIn('X_val', d)
            sps = DC.make_pseudo_target_splits(d, (0, 1))
            self.assertEqual(len(sps), 2)
            inst, rec, y = d['train_installation'], d['train_recording'], d['y_train']
            for sp in sps:
                a, e, s = sp['adapt'], sp['eval'], sp['src']
                self.assertFalse(set(a) & set(e)); self.assertFalse(set(a) & set(s)); self.assertFalse(set(e) & set(s))
                self.assertTrue(np.isin(y[np.concatenate([a, e, s])], [0, 1]).all())          # no unknown class
                tgt = np.concatenate([a, e])
                self.assertEqual(len(set(inst[tgt])), 2)                                     # one installation per class
                for c in (0, 1):
                    names = sorted(set(inst[y == c]))
                    self.assertEqual(set(inst[tgt][y[tgt] == c]), {names[sp['r']]})
                    self.assertTrue((inst[s][y[s] == c] != names[sp['r']]).all())
                keys = sorted(set(rec[tgt]))
                for i, k in enumerate(keys):                                                 # even rank -> adapt, odd -> eval
                    members = np.where(rec == k)[0]
                    self.assertTrue(np.isin(members, a if i % 2 == 0 else e).all() or not set(members) & set(tgt))
            b = DC.bundle_from_pseudo(p, 1)                                  # works without any val field
            self.assertTrue(b.is_pseudo); self.assertEqual(b.cal_key, 'train_recording')
            Xe, ye = b.load_eval()
            self.assertEqual(len(ye), len(sps[1]['eval']))

    def test_needs_two_records(self):
        import tempfile, os
        with H.TempDir() as td:
            p = os.path.join(td, 'one.npz')
            H.make_split(p, with_val=False, n_rec=1)
            with np.load(p) as dz:
                d = {k: dz[k] for k in dz.files}
            with self.assertRaises(ValueError):
                DC.make_pseudo_target_splits(d, (0, 1))

    def test_select_best_ties_to_lowest_index(self):
        self.assertEqual(DC.select_best([0.50, 0.595, 0.61]), 2)
        self.assertEqual(DC.select_best([0.50, 0.600, 0.61]), 1)
        self.assertEqual(DC.select_best([0.605, 0.61, 0.61]), 0)
        self.assertEqual(DC.select_best([0.3, np.nan, 0.5]), 2)

    def test_grids(self):
        g = DC.e4_grid()
        self.assertEqual(len(g), 18)
        self.assertEqual(g[0], dict(tau=0.1, gamma=0.1, q_hi=5.0, q_lo=1.0))
        self.assertEqual([x['q_hi'] for x in g[:4]], [5.0, 10.0, 5.0, 10.0])
        self.assertEqual(g[6]['tau'], 0.07); self.assertEqual(g[12]['tau'], 0.2)
        self.assertEqual(DC.TRAILER_TAUS, (0.3, 0.1, 0.5))


if __name__ == '__main__':
    unittest.main()
