import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import helpers_synth as H          # noqa: F401
import numpy as np
import torch

import da_common as DC
import etf_da

STEPS = 24
QUIET = lambda *a, **k: None


def art_equal(a, b, method):
    """Training products that must not depend on T_eval or on any true label of the unlabelled windows."""
    def strip(log):
        return [{k: v for k, v in r.items() if not k.endswith('_EVAL_ONLY')} for r in log]
    if strip(a['refresh_log']) != strip(b['refresh_log']):
        return 'refresh_log'
    for k in ('z_adapt', 'z_lab', 'mu', 'cal_scores', 'labeled_idx'):
        if not np.array_equal(a[k], b[k]):
            return k
    for k in ('t_hi', 't_lo', 't_guard'):
        if a[k] != b[k]:
            return k
    if a['kmeans_centers'] != b['kmeans_centers']:
        return 'kmeans_centers'
    return None


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = H.TempDir()
        cls.npz = os.path.join(cls.td.name, 'main.npz')
        cls.d = H.make_split(cls.npz)
        cls.bank_path = os.path.join(cls.td.name, 'bank.npy')
        H.make_bank(cls.npz, cls.bank_path)
        cls.vmd = etf_da.VmdBank(cls.bank_path)

    @classmethod
    def tearDownClass(cls):
        cls.vmd.close()                          # release the memory mapping first (Windows cannot delete a mapped file)
        cls.td.cleanup()

    def run_method(self, method, path=None, seed=0, **kw):
        b = DC.bundle_from_npz(path or self.npz)
        return etf_da.run_etf(b, etf_da.EtfConfig.smoke(method, STEPS, **kw), seed, self.vmd, log=QUIET)


class TestRuns(Base):
    def test_all_methods_produce_summarizable_results(self):
        for m in ('e2', 'e3', 'e4'):
            res, art = self.run_method(m)
            n_ev = int((self.d['val_part'] == 1).sum())
            self.assertEqual(res['n_val'], n_ev)
            self.assertGreater(res['n_unlabeled'], 0)
            for blk in (res['openset']['V'], res['M2_GCD+半监督KMeans']['V']):
                self.assertIn('known_acc' if blk is res['openset']['V'] else 'nmi', blk)
            self.assertIn('H', res['openset']['V']); self.assertIn('new', res['M2_GCD+半监督KMeans']['V'])
            da = res['da_v2']
            self.assertEqual(da['main_rule'], 'rule_nearest_slot' if m == 'e4' else 'rule_kmeans')
            self.assertEqual(da['secondary_rule'], {'e4': 'rule_kmeans', 'e2': 'rule_nearest_slot', 'e3': None}[m])
            self.assertEqual(len(da['refresh_log']), 0 if m == 'e2' else len(da['schedule']['refresh_steps']))
            self.assertEqual(da['thresholds']['t_guard'], da['thresholds']['t_hi'])
            self.assertEqual(da['hparams'], dict(tau=0.1, gamma=0.1, q_hi=5.0, q_lo=1.0))

    def test_write_results_layout(self):
        import json
        res, _ = self.run_method('e4')
        out = os.path.join(self.td.name, 'out')
        DC.write_results(out, {'PADERBORN_seed0': res})
        with open(os.path.join(out, 'results_exp2.json'), encoding='utf-8') as fh:
            r = json.load(fh)['PADERBORN_seed0']
        self.assertEqual(r['n_val'], res['n_val'])
        self.assertIn('m2_paderborn_kr.py', r['da_v2']['code_sha256'])
        self.assertEqual(r['da_v2']['code_sha256']['m2_paderborn_kr.py'][:8], 'e86d3c0e')

    def test_extra_losses_hook_default_empty_and_called_in_phase2_only(self):
        self.assertEqual(etf_da.extra_losses({}), {})
        calls = []

        def hook(ctx):
            calls.append(ctx['step'])
            return {}
        self.run_method('e2', extra_losses=hook)
        self.assertEqual(calls, [])
        self.run_method('e4', extra_losses=hook)
        cfg = etf_da.EtfConfig.smoke('e4', STEPS)
        self.assertEqual(calls, list(range(cfg.warmup, STEPS)))

    def test_etf_buffer_not_trained(self):
        head = etf_da.ETFHead(5, 128)
        self.assertEqual([n for n, _ in head.named_parameters() if 'etf' in n], [])
        self.assertIn('etf', dict(head.named_buffers()))

    def test_nonfinite_loss_raises(self):
        class Boom:
            pass
        def hook(ctx):
            return {'bad': ctx['z'].sum() * float('nan')}
        with self.assertRaises(FloatingPointError):
            self.run_method('e4', extra_losses=hook)


class TestLeakage(Base):
    def _shuffled_copy(self, shuffle_adapt_labels=True, shuffle_eval=True):
        d = {k: v.copy() for k, v in self.d.items()}
        rng = np.random.default_rng(123)
        part = d['val_part']
        i1, i0 = np.where(part == 1)[0], np.where(part == 0)[0]
        if shuffle_eval:
            d['X_val'][i1] = d['X_val'][i1][rng.permutation(len(i1))]
            d['y_val'][i1] = d['y_val'][i1][rng.permutation(len(i1))]
        if shuffle_adapt_labels:
            d['y_val'][i0] = d['y_val'][i0][rng.permutation(len(i0))]
        p = os.path.join(self.td.name, f'shuf_{shuffle_adapt_labels}_{shuffle_eval}.npz')
        np.savez(p, **d)
        return p

    def test_teval_and_label_shuffle_leave_training_products_identical(self):
        p = self._shuffled_copy()
        for m in ('e2', 'e3', 'e4'):
            resA, a = self.run_method(m)
            resB, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b, m), f'{m}: training product changed')
            self.assertFalse(np.array_equal(a['y_eval'], b['y_eval']))       # the evaluation input did change
            self.assertFalse(np.array_equal(a['z_eval'], b['z_eval']))

    def _replaced_copy(self):
        """T_eval rows replaced by DIFFERENT data (other class signals, other labels): changes every set-level statistic."""
        d = {k: v.copy() for k, v in self.d.items()}
        rng = np.random.default_rng(321)
        i1 = np.where(d['val_part'] == 1)[0]
        d['X_val'][i1] = H.make_signals(rng, 4, len(i1)) * 7.0 + 3.0
        d['y_val'][i1] = rng.integers(0, 5, len(i1))
        p = os.path.join(self.td.name, 'replaced_eval.npz')
        np.savez(p, **d)
        return p

    def test_teval_replaced_by_different_data_leaves_training_products_identical(self):
        p = self._replaced_copy()
        for m in ('e2', 'e3', 'e4'):
            _, a = self.run_method(m)
            _, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b, m), f'{m}: training product depends on T_eval content')
            self.assertFalse(np.array_equal(a['z_eval'], b['z_eval']))        # the evaluation input did change

    def test_yu_is_diagnostic_only(self):
        p = self._shuffled_copy(shuffle_adapt_labels=True, shuffle_eval=False)
        for m in ('e3', 'e4'):
            _, a = self.run_method(m)
            _, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b, m))
            self.assertTrue(np.array_equal(a['y_eval'], b['y_eval']))        # same T_eval, so even the metrics agree
            self.assertTrue(all(np.array_equal(a['raw_eval'][k], b['raw_eval'][k]) for k in a['raw_eval']))
            keys = [k for r in a['refresh_log'] for k in r if k.endswith('_EVAL_ONLY')]
            self.assertTrue(keys)

    def test_bundle_never_exposes_eval_before_final(self):
        b = DC.bundle_from_npz(self.npz)
        n_ev = int((self.d['val_part'] == 1).sum())
        self.assertEqual(b.n_adapt, int((self.d['val_part'] == 0).sum()))
        self.assertEqual(len(b.X_all), b.n_src + b.n_adapt)
        self.assertEqual(len(b.load_eval()[1]), n_ev)
        # pool rows requested for training never include a T_eval row
        ev_pool = set(self.d['val_pool_index'][self.d['val_part'] == 1].tolist())
        self.assertFalse(ev_pool & set(b.pool_all.tolist()))


class TestDefaultSchedule(unittest.TestCase):
    def test_default_config_is_the_spec_schedule(self):
        c = etf_da.EtfConfig()
        self.assertEqual((c.steps, c.warmup, c.ramp, c.refresh_every), (1500, 300, 200, 100))
        self.assertEqual((c.lr, c.wd, c.ema, c.d), (1e-3, 1e-4, 0.99, 128))
        self.assertEqual((c.tau, c.gamma, c.q_hi, c.q_lo), (0.1, 0.1, 5.0, 1.0))
        want = [300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400]
        for m in ('e3', 'e4'):
            self.assertEqual(etf_da.EtfConfig(method=m).refresh_steps(), want)
        self.assertEqual(len(want), 12)
        self.assertEqual(etf_da.EtfConfig(method='e2').refresh_steps(), [])
        self.assertEqual([etf_da.EtfConfig(method=m).n_classes(2) for m in ('e2', 'e3', 'e4')], [5, 3, 5])
        self.assertEqual((etf_da.BS, etf_da.N_LAB_BS), (128, 32))

    def test_phase2_beta_ramp(self):
        b = [etf_da.phase2_beta(s, 300, 200) for s in (300, 400, 499, 500, 1400)]
        self.assertEqual(b[0], 0.0)
        self.assertAlmostEqual(b[1], 0.5)
        self.assertAlmostEqual(b[2], 0.995)
        self.assertEqual(b[3:], [1.0, 1.0])

    def test_runner_default_steps_is_1500(self):
        self.assertIn("ap.add_argument('--steps', type=int, default=1500)", open(os.path.join(H.CODE, 'm2_da_v2.py'), encoding='utf-8').read())


class TestPhase2Loss(Base):
    def test_compose_hand_value(self):
        t = lambda v: torch.tensor(v)
        out = etf_da.compose_phase2_loss(t(2.0), t(1.0), t(0.5), t(4.0), 0.5, 0.1)
        self.assertAlmostEqual(float(out), 2.0 + 0.5 * 1.5 + 0.1 * 4.0, places=6)
        out = etf_da.compose_phase2_loss(t(2.0), t(1.0), t(0.5), t(4.0), 0.0, 0.1, [t(10.0)])
        self.assertAlmostEqual(float(out), 2.0 + 0.4 + 10.0, places=6)           # beta = 0 removes both pseudo-label terms

    def test_e4_unknown_loss_is_weighted_soft_ce_over_the_unknown_slots(self):
        lg = torch.tensor([[0.3, -0.2, 1.0, 0.0, -1.0], [0.1, 0.4, -0.5, 0.7, 0.2]], dtype=torch.float64)
        q = torch.tensor([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]], dtype=torch.float64)
        w = torch.tensor([1.0, 0.5], dtype=torch.float64)
        lp = lg.numpy() - np.log(np.exp(lg.numpy()).sum(1, keepdims=True))          # log-softmax over ALL five logits
        want = np.mean(w.numpy() * -(q.numpy() * lp[:, 2:]).sum(1))
        self.assertAlmostEqual(float(etf_da.unknown_loss('e4', lg, q, w, 2)), float(want), places=10)

    def test_e3_unknown_loss_is_ce_to_the_single_slot(self):
        lg = torch.tensor([[0.3, -0.2, 1.0], [0.1, 0.4, -0.5]], dtype=torch.float64)
        lp = lg.numpy() - np.log(np.exp(lg.numpy()).sum(1, keepdims=True))
        want = -lp[:, 2].mean()
        self.assertAlmostEqual(float(etf_da.unknown_loss('e3', lg, None, None, 2)), float(want), places=10)

    def _spy(self, method, **kw):
        rec = []
        orig = etf_da.compose_phase2_loss

        def spy(l_src, l_ta, l_unk, l_byol, beta, gamma, extras=()):
            out = orig(l_src, l_ta, l_unk, l_byol, beta, gamma, extras)
            rec.append(dict(beta=beta, gamma=gamma, src=float(l_src), ta=float(l_ta), unk=float(l_unk), byol=float(l_byol), out=float(out)))
            return out
        with mock.patch.object(etf_da, 'compose_phase2_loss', spy):
            self.run_method(method, **kw)
        return rec

    def test_phase2_loss_composition_in_the_run(self):
        cfg = etf_da.EtfConfig.smoke('e4', STEPS)
        for m in ('e3', 'e4'):
            rec = self._spy(m, gamma=0.37)
            self.assertEqual(len(rec), STEPS - cfg.warmup, m)                    # phase 2 from step == warmup on
            want_beta = [min(1.0, max(0.0, (s - cfg.warmup) / cfg.ramp)) for s in range(cfg.warmup, STEPS)]
            self.assertEqual([r['beta'] for r in rec], want_beta)
            self.assertEqual(want_beta[0], 0.0); self.assertEqual(want_beta[-1], 1.0)
            for r in rec:
                self.assertEqual(r['gamma'], 0.37)
                self.assertAlmostEqual(r['out'], r['src'] + r['beta'] * (r['ta'] + r['unk']) + 0.37 * r['byol'], places=4)
                self.assertGreaterEqual(r['ta'], 0.0); self.assertGreaterEqual(r['unk'], 0.0)

    def test_e2_never_enters_phase2(self):
        self.assertEqual(self._spy('e2'), [])


class TestInference(unittest.TestCase):
    def setUp(self):
        self.etf = DC.make_etf(5, 128, 0).astype(np.float64)
        self.mu = self.etf[:2]
        self.z = self.etf[[0, 1, 2, 3, 4, 2]]
        self.s, _ = DC.gate_scores(self.z, self.mu)

    def test_gate_direction_and_boundary(self):
        self.assertTrue(etf_da.is_rejected(np.array([0.49]), 0.5)[0])
        self.assertFalse(etf_da.is_rejected(np.array([0.5]), 0.5)[0])           # s == t_guard is accepted
        self.assertFalse(etf_da.is_rejected(np.array([0.9]), 0.5)[0])
        raw, rej = etf_da.infer_base(self.z, self.s, 0.5, self.etf, 2)
        self.assertEqual(rej.tolist(), [False, False, True, True, True, True])    # known ETF vectors score 1, unknown ones -1/4
        self.assertEqual(raw.tolist(), [0, 1, -1, -1, -1, -1])

    def test_nearest_slot_ids_are_n_known_plus_slot(self):
        raw, rej = etf_da.infer_base(self.z, self.s, 0.5, self.etf, 2)
        out = etf_da.infer_nearest_slot(self.z, raw, rej, self.etf, 2)
        self.assertEqual(out.tolist(), [0, 1, 2, 3, 4, 2])                       # rejected windows get ids 2..4
        self.assertEqual(raw.tolist(), [0, 1, -1, -1, -1, -1])                   # input not modified

    def test_kmeans_ids_are_offset_by_n_known(self):
        rng = np.random.default_rng(0)
        za = np.concatenate([self.etf[[2, 3, 4]] + 0.01 * rng.standard_normal((3, 128)) for _ in range(6)])
        raw, rej = etf_da.infer_base(self.z, self.s, 0.5, self.etf, 2)
        out, info = etf_da.infer_kmeans(za, self.z, raw, rej, 2, 0)
        self.assertEqual(info['status'], 'ok')
        self.assertEqual(out[:2].tolist(), [0, 1])
        self.assertTrue(set(out[2:].tolist()) <= {2, 3, 4})
        self.assertEqual(len(set(out[2:5].tolist())), 3)                          # three separated clusters get three ids
        self.assertEqual(out[5], out[2])                                          # same slot vector, same cluster


class TestRunnerNeedsHparams(Base):
    def _run(self, method, *extra):
        env = dict(os.environ, PUMP_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
        cmd = [sys.executable, os.path.join(H.CODE, 'm2_da_v2.py'), '--data', self.npz, '--method', method, '--tag', 'DA2_X',
               '--device', 'cpu', '--out-root', os.path.join(self.td.name, 'o'), '--vmd-bank', self.bank_path, *extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)

    def test_real_etf_run_without_hparams_is_refused(self):
        for m in ('e2', 'e3', 'e4'):
            r = self._run(m)
            self.assertNotEqual(r.returncode, 0, m)
            self.assertIn('--hparams', r.stderr + r.stdout, m)
            self.assertFalse(os.path.exists(os.path.join(self.td.name, 'o', 'DA2_X', 'results_exp2.json')))

    def test_smoke_run_without_hparams_is_allowed(self):
        r = self._run('e2', '--smoke-steps', '8')
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])


class TestWindowsFileRule(unittest.TestCase):
    """Windows cannot delete a file that is still open or memory-mapped (WinError 32). H.TempDir emulates that rule on any OS."""
    def _bank(self, td):
        p = os.path.join(td, 'm.npz')
        H.make_split(p, n_per=2)
        b = os.path.join(td, 'bank.npy')
        H.make_bank(p, b)
        return b

    def test_unclosed_vmd_bank_is_detected(self):
        if not os.path.isdir('/proc/self'):
            self.skipTest('no /proc: the operating system enforces the rule itself')
        with self.assertRaisesRegex(AssertionError, 'still open or memory-mapped'):
            with H.TempDir() as td:
                vmd = etf_da.VmdBank(self._bank(td))
                vmd.rows([0, 1])

    def test_closed_vmd_bank_passes_and_rows_are_copies(self):
        with H.TempDir() as td:
            with etf_da.VmdBank(self._bank(td)) as vmd:
                r = vmd.rows([1, 0])
            self.assertEqual(tuple(r.shape[:1]), (2,))
            self.assertIsNone(vmd.arr)
            self.assertEqual(r.dtype.is_floating_point, True)          # still readable after close


if __name__ == '__main__':
    unittest.main()
