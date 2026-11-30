"""Tests of the baselines TRAILER, NCDLR, OVANet (baselines_da1.py). Small CPU runs on a synthetic split; formulas checked
against hand-computed closed forms and against verbatim copies of the official OVANet functions (utils/loss.py)."""
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import helpers_synth as H
import numpy as np
import torch
import torch.nn.functional as F

import baselines_da1 as B
import da_common as DC
import select_hparams_etf as SH

STEPS = 24
QUIET = lambda *a, **k: None
NS = lambda smoke: type('A', (), dict(steps=1500, smoke_steps=smoke, device='cpu'))()


# ---------------------------------------------------------------------------- verbatim OVANet reference (utils/loss.py, .cuda() removed)
def official_ova_loss(out_open, label):
    out_open = F.softmax(out_open, 1)
    label_p = torch.zeros((out_open.size(0), out_open.size(2))).long()
    label_range = torch.arange(0, out_open.size(0)).long()
    label_p[label_range, label] = 1
    label_n = 1 - label_p
    open_loss_pos = torch.mean(torch.sum(-torch.log(out_open[:, 1, :] + 1e-8) * label_p, 1))
    open_loss_neg = torch.mean(torch.max(-torch.log(out_open[:, 0, :] + 1e-8) * label_n, 1)[0])
    return open_loss_pos, open_loss_neg


def official_open_entropy(out_open):
    out_open = F.softmax(out_open, 1)
    return torch.mean(torch.mean(torch.sum(-out_open * torch.log(out_open + 1e-8), 1), 1))


def bin_entropy(d):
    p = 1 / (1 + math.exp(-d))
    return -p * math.log(p) - (1 - p) * math.log(1 - p)


class TestOvaFormulas(unittest.TestCase):
    def test_ova_loss_hand_computed(self):
        # one window, 3 classes, label 0. rows: index 0 = "is not", index 1 = "is" (softmax over that axis)
        out = torch.tensor([[[0.0, 1.0, -1.0], [2.0, 0.0, 0.0]]])
        pos, neg = B.ova_loss(out, torch.tensor([0]))
        self.assertAlmostEqual(float(pos), math.log(1 + math.exp(-2.0)), places=6)            # -log sigmoid(2) for class 0
        # negatives: class 1 -> -log sigmoid(-1) = log(1+e^1)? (not=1, is=0: p_not = e/(e+1)) ; class 2 (not=-1, is=0: p_not = 1/(1+e))
        cands = [-math.log(math.e / (math.e + 1)), -math.log(1 / (1 + math.e))]
        self.assertAlmostEqual(float(neg), max(cands), places=6)
        self.assertAlmostEqual(float(neg), math.log(1 + math.e), places=6)                    # the hardest negative is class 2

    def test_ova_loss_batch_matches_official_copy(self):
        g = torch.Generator().manual_seed(0)
        out = torch.randn(7, 2, 4, generator=g) * 3
        lab = torch.tensor([0, 1, 2, 3, 0, 1, 2])
        a, b = B.ova_loss(out, lab), official_ova_loss(out, lab)
        for x, y in zip(a, b):
            self.assertAlmostEqual(float(x), float(y), places=6)

    def test_open_entropy_hand_computed_and_official(self):
        out = torch.tensor([[[0.0, 1.0], [2.0, 0.0]]])            # class 0: "is" - "is not" = 2 ; class 1: -1
        want = 0.5 * (bin_entropy(2.0) + bin_entropy(-1.0))
        self.assertAlmostEqual(float(B.open_entropy(out)), want, places=6)
        g = torch.Generator().manual_seed(1)
        out = torch.randn(9, 2, 4, generator=g) * 2
        self.assertAlmostEqual(float(B.open_entropy(out)), float(official_open_entropy(out)), places=6)

    def test_classifier_is_cosine_with_temperature_and_weight_norm(self):
        c = B.CosineClassifier(6, 4)
        x = torch.randn(5, 6) * 7
        c.weight_norm()
        self.assertTrue(torch.allclose(c.fc.weight.norm(dim=1), torch.ones(4), atol=1e-6))
        want = F.normalize(x) @ c.fc.weight.T / 0.05
        self.assertTrue(torch.allclose(c(x), want, atol=1e-5))
        self.assertTrue(float(c(x).abs().max()) <= 1 / 0.05 + 1e-4)

    def test_decide_rule_threshold_half_on_not_probability_of_predicted_class(self):
        class Fixed(torch.nn.Module):
            def __init__(self, out): super().__init__(); self.out = out
            def forward(self, f): return self.out
        c1 = Fixed(torch.tensor([[5.0, 0.0], [0.0, 5.0]]))
        # window 0: predicted class 0, not-prob of class 0 = sigmoid(1) > 0.5 -> unknown ; window 1: class 1, not-prob = sigmoid(-1) -> known
        o = torch.zeros(2, 2, 2); o[0, 0, 0], o[0, 1, 0] = 1.0, 0.0; o[1, 0, 1], o[1, 1, 1] = -1.0, 0.0
        c2 = Fixed(o.view(2, 4))
        pred, unk, rej = B.ova_decide(c1, c2, torch.zeros(2, 3))
        self.assertEqual(pred.tolist(), [0, 1])
        self.assertEqual(rej.tolist(), [True, False])
        self.assertAlmostEqual(float(unk[0]), 1 / (1 + math.exp(-1.0)), places=6)


class TestTrailerPieces(unittest.TestCase):
    def test_schedule_table(self):
        rows = [B.trailer_schedule(s, 1500, 300) for s in (0, 1, 150, 299, 300, 301, 600, 899, 900, 1498, 1499)]
        print('\nTRAILER schedule (step phase alpha lambda w pu_refine):')
        for r in rows:
            print(f"  {r['step']:5d} {r['phase']} {r['alpha']:.1f} {r['lam']:.4f} {r['w']:.4f} {r['pu_refine']}")
        for r in rows[:4]:
            self.assertEqual((r['phase'], r['alpha'], r['lam'], r['w'], r['pu_refine']), (1, 5.0, 1.0, 0.0, False))
        by = {r['step']: r for r in rows}
        self.assertEqual((by[300]['phase'], by[300]['alpha'], by[300]['lam'], by[300]['pu_refine']), (2, 1.0, 1.0, True))
        self.assertAlmostEqual(by[899]['lam'], 1 - 599 / 1199, places=9)
        self.assertEqual(by[1499]['lam'], 0.0)
        self.assertEqual(by[1499]['w'], 1.0)
        lam = [B.trailer_schedule(s, 1500, 300)['lam'] for s in range(1500)]
        self.assertTrue(all(a >= b for a, b in zip(lam, lam[1:])))

    def test_rho_ramp(self):
        r = lambda s: B.trailer_rho(s, 1500, 300)
        self.assertEqual([r(100), r(200), r(300)], [0.3, 0.3, 0.3])
        self.assertAlmostEqual(r(1400), 0.9, places=9)                       # last selection that is ever used
        self.assertAlmostEqual(r(800), 0.3 + 0.6 * 500 / 1100, places=9)
        self.assertTrue(all(r(a) <= r(a + 100) for a in range(0, 1400, 100)))

    def test_vpu_loss_closed_form(self):
        pu = torch.tensor([0.2, 0.6]).log()
        pl = torch.tensor([0.9, 0.5]).log()
        want = math.log(0.8) - math.log(2) - 0.5 * (math.log(0.9) + math.log(0.5))
        self.assertAlmostEqual(float(B.vpu_loss(pu, pl)), want, places=6)
        self.assertAlmostEqual(float(B.vpu_mix_reg(torch.tensor([-1.0, -2.0]), torch.tensor([-1.5, -2.0]))), 0.25 / 2, places=7)

    def test_entropy_regulariser_is_kl_to_uniform(self):
        lg = torch.tensor([[1.0, 0.0, -1.0, 0.5, 0.2], [0.3, 0.3, 0.9, -0.2, 0.0]])
        p = F.softmax(lg / 0.3, 1).mean(0)
        want = float((p * torch.log(p * 5)).sum())
        self.assertAlmostEqual(float(B.entropy_kl_uniform(lg)), want, places=6)
        self.assertAlmostEqual(float(B.entropy_kl_uniform(torch.zeros(4, 5))), 0.0, places=6)

    def test_sinkhorn_marginals(self):
        g = torch.Generator().manual_seed(0)
        lg = torch.rand(40, 5, generator=g) * 2 - 1
        out, Q = B.sinkhorn_trailer(lg, return_plan=True)
        self.assertTrue(torch.allclose(out.sum(1), torch.ones(40), atol=1e-5))            # each window: a distribution over the slots
        self.assertTrue(np.allclose(Q.sum(0).numpy(), 1 / 40, atol=1e-12))               # sample marginal exact after the last step
        _, Q200 = B.sinkhorn_trailer(lg, iters=300, return_plan=True)
        self.assertTrue(np.allclose(Q200.sum(1).numpy(), 1 / 5, atol=1e-6))               # class marginal uniform at convergence
        # 3 iterations are not converged: the class marginal is only approximately uniform
        self.assertGreater(float(np.abs(Q.sum(1).numpy() - 0.2).max()), 1e-9)

    def test_info_nce_matches_manual(self):
        g = torch.Generator().manual_seed(0)
        f = torch.randn(6, 4, generator=g)
        fn = F.normalize(f, dim=1)
        S = fn @ fn.T / 0.1
        tot = 0.0
        for i in range(6):
            j = (i + 3) % 6
            others = [k for k in range(6) if k != i]
            tot += -(S[i, j] - torch.logsumexp(S[i, others], 0))
        # the official construction keeps only the positive and the 2B-2 negatives in the denominator
        tot2 = 0.0
        for i in range(6):
            j = (i + 3) % 6
            den = [k for k in range(6) if k not in (i, j)]
            tot2 += float(-(S[i, j] - torch.logsumexp(torch.cat([S[i, [j]], S[i, den]]), 0)))
        self.assertAlmostEqual(float(B.info_nce(f)), tot2 / 6, places=5)


class TestRelaxedOT(unittest.TestCase):
    def test_w_parameterisation(self):
        ot = B.RelaxedOT(5)
        w = ot.w().detach()
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        self.assertTrue(bool((w[:-1] >= w[1:]).all()))
        self.assertTrue(torch.allclose(w, ot.w0(), atol=1e-6))                            # k = 5 is the prior
        for k in (0.5, 2.0, 9.0):
            with torch.no_grad():
                ot.learn_k.fill_(k)
            w = ot.w()
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
            self.assertTrue(bool((w[:-1] >= w[1:]).all()))
        # smaller k means a steeper w (larger first weight)
        with torch.no_grad():
            ot.learn_k.fill_(0.5)
        steep = float(ot.w()[0])
        with torch.no_grad():
            ot.learn_k.fill_(9.0)
        self.assertGreater(steep, float(ot.w()[0]))

    def test_kl_term_and_gradient(self):
        ot = B.RelaxedOT(5)
        with torch.no_grad():
            ot.learn_k.fill_(3.0)
        r = ot.reg()
        w0, w = ot.w0().detach(), ot.w().detach()
        self.assertAlmostEqual(float(r), float((w0 * (w0.log() - w.log())).sum()) / 5, places=7)
        self.assertGreater(float(r), 0.0)
        r.backward()
        self.assertGreater(abs(float(ot.learn_k.grad)), 0.0)                              # the KL term pulls learn_k
        ot2 = B.RelaxedOT(5)
        self.assertAlmostEqual(float(ot2.reg()), 0.0, places=7)                           # zero at the prior
        ot2.reg().backward()
        self.assertAlmostEqual(float(ot2.learn_k.grad), 0.0, places=6)

    def test_transport_loss_gradient_reaches_learn_k(self):
        ot = B.RelaxedOT(5, J=64, gamma=0.0)
        g = torch.Generator().manual_seed(0)
        ot.memory.copy_(torch.rand(64, 5, generator=g) * 2 - 1)
        Q = ot.plan()
        (-(Q * ot.memory).sum(1).mean()).backward()
        self.assertGreater(abs(float(ot.learn_k.grad)), 0.0)

    def test_plan_rows_sum_to_one_and_order_follows_mass(self):
        g = torch.Generator().manual_seed(0)
        mem = torch.rand(80, 5, generator=g) * 0.2 - 0.1
        mem[:60, 3] += 0.9                                                                # prototype 3 dominates the buffer
        ot = B.RelaxedOT(5, J=80)
        with torch.no_grad():
            ot.learn_k.fill_(-0.5)                                                        # a steep w (the prior k = 5 is almost flat)
        Q = ot.plan(mem).detach()
        self.assertTrue(torch.allclose(Q.sum(1), torch.ones(80), atol=1e-5))
        self.assertEqual(int(Q.sum(0).argmax()), 3)                                       # the heaviest prototype gets the largest w
        # relabelling the prototypes relabels the plan (the order is by mass, not by index)
        perm = torch.tensor([4, 2, 0, 3, 1])
        Qp = ot.plan(mem[:, perm]).detach()
        self.assertTrue(torch.allclose(Qp, Q[:, perm], atol=1e-6))
        # the column masses follow w sorted by buffer mass
        w = ot.w().detach()
        order = torch.argsort(F.softmax((mem - mem.max()) / 0.05, dim=1).sum(0), descending=True)
        self.assertEqual(int(order[0]), 3)
        self.assertGreater(float(w[0]), float(w[-1]))

    def test_buffer_fill_and_ring(self):
        ot = B.RelaxedOT(3, J=10)
        a = torch.arange(12, dtype=torch.float32).view(4, 3)
        ids = ot.update_buffer(a)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(ot.memory[:4].tolist(), a.tolist())
        self.assertEqual(ot.memory[4:8].tolist(), a.tolist())                              # first call repeats the batch (SKMemory.initial)... then overwritten
        b = torch.full((4, 3), -1.0)
        ids = ot.update_buffer(b)
        self.assertEqual(ids.tolist(), [4, 5, 6, 7])
        ids = ot.update_buffer(b + 1)
        self.assertEqual(ids.tolist(), [8, 9, 0, 1])                                       # wraps around
        self.assertEqual(ot.memory[8:].tolist(), (b + 1)[:2].tolist())

    def test_forward_returns_assignments_of_the_new_rows_and_moves_learn_k(self):
        ot = B.RelaxedOT(5, J=64)
        g = torch.Generator().manual_seed(0)
        lg = torch.rand(16, 5, generator=g) * 2 - 1
        k0 = float(ot.learn_k)
        q = ot(lg)
        self.assertEqual(tuple(q.shape), (16, 5))
        self.assertTrue(torch.allclose(q.sum(1), torch.ones(16), atol=1e-5))
        self.assertNotEqual(float(ot.learn_k), k0)

    def test_loss_form(self):
        cos = torch.tensor([[0.5, -0.2, 0.1], [0.0, 1.0, 0.0]])
        t = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]])
        self.assertAlmostEqual(float(B.ncdlr_loss(cos, t)), -(0.5 + 0.8) / 2, places=6)


class TestConstants(unittest.TestCase):
    def test_official_numbers_are_named_constants(self):
        want = dict(TRAILER_ALPHA_WARMUP=5.0, TRAILER_ALPHA=1.0, TRAILER_ENTROPY_TEMP=0.3, TRAILER_PU_MIX_WEIGHT=0.03, TRAILER_PU_BETA=0.3,
                    TRAILER_PU_THRESHOLD=0.5, TRAILER_PU_HIDDEN=256, TRAILER_PSEUDO_EPOCH=100, TRAILER_RHO_START=0.3, TRAILER_RHO_END=0.9,
                    SK_EPS=0.05, SK_ITERS=3, CONTRAST_TEMP=0.1, NCDLR_OUTER_ITERS=10, NCDLR_LR_W=0.1, NCDLR_MOMENTUM=0.99, NCDLR_CLIP=1.0,
                    NCDLR_GAMMA=500.0, NCDLR_K_INIT=5.0, NCDLR_BUFFER=2048, NCDLR_ALPHA=1.0, OVA_TEMP=0.05, OVA_MULTI=0.1,
                    OVA_THRESHOLD=0.5, OVA_KMEANS_K=3, N_UNKNOWN_SLOTS=3)
        for k, v in want.items():
            self.assertEqual(getattr(B, k), v, k)
        self.assertEqual(B.TRAILER_TAUS, (0.3, 0.1, 0.5))
        src = open(B.__file__, encoding='utf-8').read()
        for k in want:
            self.assertRegex(src, rf'(?m)^({k}\b|[A-Z_]+, {k}\b)', k)
        for k in ('TRAILER_ALPHA_WARMUP', 'NCDLR_GAMMA', 'OVA_TEMP', 'NCDLR_BUFFER', 'SK_EPS'):
            ln = [ln for ln in src.splitlines() if ln.startswith(k)][0]
            self.assertIn('#', ln, f'{k} needs a comment naming the official file')


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.npz = os.path.join(cls.td.name, 'main.npz')
        cls.d = H.make_split(cls.npz)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def run_method(self, method, path=None, seed=0, steps=STEPS, **kw):
        b = DC.bundle_from_npz(path or self.npz, need_pool=False)
        return B.run_baseline(method, b, NS(steps), kw, seed, None, log=QUIET)


def art_equal(a, b):
    def strip(log):
        return [{k: v for k, v in r.items() if not k.endswith('_EVAL_ONLY')} for r in log]
    for k in ('z_adapt', 'z_lab', 'labeled_idx'):
        if not np.array_equal(a[k], b[k]):
            return k
    if a['loss_trace'] != b['loss_trace']:
        return 'loss_trace'
    if a['kmeans_centers'] != b['kmeans_centers']:
        return 'kmeans_centers'
    for k in ('epoch_log', 'ot_log'):
        if k in a and strip(a[k]) != strip(b[k]):
            return k
    return None


class TestRuns(Base):
    def test_three_baselines_finish_and_layout(self):
        n_ev = int((self.d['val_part'] == 1).sum())
        for m, main, sec in (('trailer', 'rule_nearest_slot', 'rule_kmeans'), ('ncdlr', 'rule_nearest_slot', 'rule_kmeans'),
                             ('ovanet', 'rule_kmeans', None)):
            res, art = self.run_method(m)
            self.assertEqual(res['n_val'], n_ev, m)
            self.assertGreater(res['n_unlabeled'], 0)
            for k in ('known_acc', 'unk_recall', 'H', 'known_recall_mean'):
                self.assertIn(k, res['openset']['V'], m)
            self.assertIn('nmi', res['M2_GCD+半监督KMeans']['V'])
            da = res['da_v2']
            self.assertEqual((da['method'], da['main_rule'], da['secondary_rule']), (m, main, sec))
            self.assertEqual(da['schedule']['steps'], STEPS)
            self.assertEqual(len(art['loss_trace']), STEPS)
            self.assertTrue(all(np.isfinite(art['loss_trace'])))
            if sec:
                self.assertIn(sec, da)
            self.assertIn(main, da)

    def test_results_written_and_summarizable(self):
        res, _ = self.run_method('ovanet')
        out = os.path.join(self.td.name, 'runs', 'DA1_E0p_C1_f1_seed0')       # summarize_da1.py reads this tag pattern
        DC.write_results(out, {'PADERBORN_seed0': res})
        r = subprocess.run([sys.executable, str(H.CODE / 'summarize_da1.py'), '--root', os.path.join(self.td.name, 'runs'),
                            '--out', os.path.join(self.td.name, 's.csv')], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('1 runs', r.stdout)
        chk = subprocess.run([sys.executable, str(H.CODE / 'check_run.py'), '--root', os.path.join(self.td.name, 'runs'),
                              '--tag', 'DA1_E0p_C1_f1_seed0', '--steps', str(STEPS)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stdout)

    def test_trailer_uses_tau_and_records_pseudo_epochs(self):
        res, art = self.run_method('trailer', tau=0.5)
        self.assertEqual(res['da_v2']['hparams'], {'tau': 0.5})
        cfg = B.BaseConfig.smoke('trailer', STEPS)
        self.assertEqual(len(art['epoch_log']), (STEPS - 1) // cfg.epoch_len)
        self.assertTrue(any(k.endswith('_EVAL_ONLY') for r in art['epoch_log'] for k in r))
        self.assertEqual(art['epoch_log'][-1]['rho'], B.trailer_rho(art['epoch_log'][-1]['step'], STEPS, cfg.warmup, cfg.epoch_len))

    def test_ovanet_with_fewer_than_three_adapt_rejected_is_not_invalid(self):
        orig = B.ova_decide
        with mock.patch.object(B, 'ova_decide', lambda C1, C2, f: orig(C1, C2, f, thr=2.0)):      # nothing is rejected
            res, _ = self.run_method('ovanet')
        da = res['da_v2']
        self.assertEqual(da['n_adapt_rejected'], 0)
        self.assertTrue(da['rule_kmeans']['info']['status'].startswith('insufficient'))
        self.assertTrue(math.isnan(res['M2_GCD+半监督KMeans']['V']['new']))
        self.assertTrue(math.isnan(res['M2_GCD+半监督KMeans']['V']['nmi']))
        self.assertTrue(np.isfinite(res['openset']['V']['H']))                                      # H is still defined

    def test_nonfinite_loss_raises(self):
        orig = B.open_entropy
        with mock.patch.object(B, 'open_entropy', lambda o: orig(o) * float('nan')):
            with self.assertRaises(FloatingPointError):
                self.run_method('ovanet')
        with mock.patch.object(B, 'info_nce', lambda f, t=0.1: f.sum() * float('nan')):
            with self.assertRaises(FloatingPointError):
                self.run_method('trailer')
            with self.assertRaises(FloatingPointError):
                self.run_method('ncdlr')

    def test_baselines_reject_vmd_bank(self):
        with self.assertRaises(ValueError):
            B.run_baseline('trailer', DC.bundle_from_npz(self.npz, need_pool=False), NS(STEPS), {}, 0, object(), log=QUIET)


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

    def test_teval_permutation_and_label_shuffle_leave_training_products_identical(self):
        p = self._shuffled_copy()
        for m in ('trailer', 'ncdlr', 'ovanet'):
            _, a = self.run_method(m)
            _, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b), f'{m}: training product changed')
            self.assertFalse(np.array_equal(a['y_eval'], b['y_eval']))
            self.assertFalse(np.array_equal(a['z_eval'], b['z_eval']))

    def test_teval_replaced_by_different_data_leaves_training_products_identical(self):
        d = {k: v.copy() for k, v in self.d.items()}
        rng = np.random.default_rng(321)
        i1 = np.where(d['val_part'] == 1)[0]
        d['X_val'][i1] = H.make_signals(rng, 4, len(i1)) * 7.0 + 3.0           # different content, not a permutation
        d['y_val'][i1] = rng.integers(0, 5, len(i1))
        p = os.path.join(self.td.name, 'replaced_eval.npz')
        np.savez(p, **d)
        for m in ('trailer', 'ncdlr', 'ovanet'):
            _, a = self.run_method(m)
            _, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b), f'{m}: training product depends on T_eval content')
            self.assertFalse(np.array_equal(a['z_eval'], b['z_eval']))

    def test_yu_is_diagnostic_only(self):
        p = self._shuffled_copy(shuffle_adapt_labels=True, shuffle_eval=False)
        for m in ('trailer', 'ncdlr', 'ovanet'):
            ra, a = self.run_method(m)
            rb, b = self.run_method(m, path=p)
            self.assertIsNone(art_equal(a, b), m)
            self.assertTrue(np.array_equal(a['y_eval'], b['y_eval']))
            self.assertTrue(all(np.array_equal(a['raw_eval'][k], b['raw_eval'][k]) for k in a['raw_eval']))
            self.assertEqual(json.dumps(ra['openset']['V'], sort_keys=True), json.dumps(rb['openset']['V'], sort_keys=True))
        _, a = self.run_method('trailer')
        keys = [k for r in a['epoch_log'] for k in r if k.endswith('_EVAL_ONLY')]
        self.assertTrue(keys)

    def test_baseline_source_never_reads_eval_outside_the_final_step(self):
        src = open(B.__file__, encoding='utf-8').read()
        self.assertEqual(src.count('bundle.load_eval()'), 2)              # the shared 5-ETF inference (TRAILER, NCDLR) and OVANet
        for m in ('trailer', 'ncdlr', 'ovanet'):
            b = DC.bundle_from_npz(self.npz, need_pool=False)
            calls = []
            orig = b._load_eval
            b._load_eval = lambda: (calls.append(1), orig())[1]
            B.run_baseline(m, b, NS(STEPS), {}, 0, None, log=QUIET)
            self.assertEqual(calls, [1], m)                                # T_eval is read exactly once per run
        self.assertNotIn('y_adapt', src)
        self.assertNotIn('.y_adapt', src)                                   # true labels of T_adapt are never touched
        self.assertNotIn('y_val', src)


class TestRunnerAndInvalid(Base):
    def _drv(self, body, extra_args):
        drv = os.path.join(self.td.name, 'drv.py')
        open(drv, 'w').write(textwrap.dedent(f'''
            import sys, runpy
            sys.path.insert(0, {str(H.CODE)!r})
            import baselines_da1 as B
            {body}
            sys.argv = ['m2_da_v2.py'] + {extra_args!r}
            runpy.run_path({str(H.CODE / 'm2_da_v2.py')!r}, run_name='__main__')
        '''))
        return drv

    def _run(self, body, method, tag, extra=()):
        out = os.path.join(self.td.name, 'out')
        args = ['--data', self.npz, '--method', method, '--tag', tag, '--smoke-steps', '16', '--device', 'cpu', '--out-root', out, *extra]
        env = dict(os.environ, PUMP_DEVICE='cpu', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run([sys.executable, self._drv(body, args)], capture_output=True, text=True, env=env, timeout=600), out

    def test_injected_nan_gives_nonzero_exit_and_no_result_and_matches_the_ps_detector(self):
        r, out = self._run('B.open_entropy = lambda o: o.sum() * float("nan")', 'ovanet', 'DA2_OVANET_X')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('FloatingPointError', r.stderr)
        self.assertFalse(os.path.exists(os.path.join(out, 'DA2_OVANET_X', 'results_exp2.json')))
        # da2_common.ps1 (Invoke-Run) flags a failed run by exit code and by this pattern in the log; the pattern must match the message
        ps = (H.CODE / 'da2_common.ps1').read_text()
        self.assertIn('loss=(nan|inf|-inf)|FloatingPointError|non-finite', ps)
        self.assertIn('Add-Invalid $Tag $Method $Split $Seed "exit_code_$LASTEXITCODE" $log', ps)
        self.assertRegex(r.stderr, r'FloatingPointError|non-finite')

    def test_trailer_real_run_needs_selection_file(self):
        env = dict(os.environ, PUMP_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
        base = [sys.executable, str(H.CODE / 'm2_da_v2.py'), '--data', self.npz, '--method', 'trailer', '--tag', 'DA2_TRAILER_Y',
                '--steps', '10', '--device', 'cpu', '--out-root', os.path.join(self.td.name, 'out2')]
        r = subprocess.run(base, capture_output=True, text=True, env=env, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('hparams_TRAILER.json', r.stderr + r.stdout)
        hp = os.path.join(self.td.name, 'hp.json')
        json.dump(dict(smoke=True, selected=dict(tau=0.1)), open(hp, 'w'))
        r = subprocess.run(base + ['--hparams', hp], capture_output=True, text=True, env=env, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('smoke', r.stderr + r.stdout)

    def test_runner_finishes_all_three_and_uses_selected_tau(self):
        hp = os.path.join(self.td.name, 'hp_real.json')
        json.dump(dict(smoke=False, selected=dict(tau=0.5)), open(hp, 'w'))
        env = dict(os.environ, PUMP_DEVICE='cpu', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
        for m in ('trailer', 'ncdlr', 'ovanet'):
            out = os.path.join(self.td.name, 'out3')
            cmd = [sys.executable, str(H.CODE / 'm2_da_v2.py'), '--data', self.npz, '--method', m, '--tag', f'DA2_{m.upper()}_Z',
                   '--smoke-steps', '16', '--device', 'cpu', '--out-root', out, '--seeds', '0']
            if m == 'trailer':
                cmd += ['--hparams', hp, '--vmd-bank', os.path.join(self.td.name, 'does_not_exist.npy')]   # the bank is ignored by baselines
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            res = json.load(open(os.path.join(out, f'DA2_{m.upper()}_Z', 'results_exp2.json'), encoding='utf-8'))['PADERBORN_seed0']
            self.assertEqual(res['da_v2']['schedule']['steps'], 16)
            self.assertIn('baselines_da1.py', res['da_v2']['code_sha256'])
            if m == 'trailer':
                self.assertEqual(res['da_v2']['hparams'], {'tau': 0.5})
            chk = subprocess.run([sys.executable, str(H.CODE / 'check_run.py'), '--root', out, '--tag', f'DA2_{m.upper()}_Z', '--smoke'],
                                 capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stdout)


class TestTrailerSelection(unittest.TestCase):
    def test_selection_runs_on_train_only_files_and_is_resumable(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'motor2_100_ch1245_C1_fold1.npz')
            H.make_split(p, with_val=False, n_per=20)                       # no X_val / val_* at all
            files = [('C1_f1', p)]
            with mock.patch.object(DC, 'TRAILER_TAUS', (0.3, 0.1)):
                out = SH.run_selection('trailer', files, td, os.path.join(td, 'cache'), smoke_steps=12, log=QUIET)
                self.assertTrue(out['smoke'])
                self.assertEqual(out['n_pseudo_splits'], 2)
                self.assertEqual(out['method'], 'TRAILER')
                self.assertEqual(out['selected_index'], DC.select_best(out['scores']))
                saved = json.load(open(os.path.join(td, 'hparams_TRAILER.json')))
                self.assertIn(saved['selected']['tau'], (0.3, 0.1))
                self.assertIn('baselines_da1.py', saved['code_sha256'])
                with mock.patch.object(B, 'run_trailer', side_effect=AssertionError('retrained')), \
                        mock.patch.dict(B._RUNNERS, {'trailer': mock.Mock(side_effect=AssertionError('retrained'))}):
                    out2 = SH.run_selection('trailer', files, td, os.path.join(td, 'cache'), smoke_steps=12, log=QUIET)
                self.assertEqual(out['scores'], out2['scores'])

    def test_metric_is_nearest_of_five_etf_vectors_known_recall(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'x.npz')
            H.make_split(p, with_val=False, n_per=20)
            b = DC.bundle_from_pseudo(p, 0)
            res, art = B.run_baseline('trailer', b, NS(12), {'tau': 0.3}, 0, None, log=QUIET)
            raw, y = art['raw_eval']['rule_nearest_slot'], art['y_eval']
            want = np.mean([(raw[y == c] == i).mean() for i, c in enumerate(b.known)])
            self.assertAlmostEqual(SH.metric_of(res), float(want), places=12)


class TestScripts(unittest.TestCase):
    def test_new_ps1_scripts(self):
        for name in ('run_select_trailer.ps1', 'run_batch_baselines.ps1'):
            t = (H.CODE / name).read_text()
            t.encode('ascii')
            self.assertEqual(t.count('{'), t.count('}'))
            self.assertIn('$ErrorActionPreference = "Continue"', t)
            self.assertIn('da2_common.ps1', t)
            self.assertIn('Set-DaEnv', t)
            self.assertIn('Test-CodeManifest', t)
            self.assertIn('Test-Gate', t)
        b = (H.CODE / 'run_batch_baselines.ps1').read_text()
        self.assertIn('hparams_TRAILER.json', b)
        self.assertIn('smoke -ne $false', b)
        self.assertIn('Test-RunFinished', b)
        self.assertIn('Invoke-Run', b)
        self.assertIn('DA2_$($m.ToUpper())_${c}_f${f}_seed$s', b)
        self.assertIn('@("trailer","ncdlr","ovanet")', b)
        self.assertNotIn('--vmd-bank', b)
        s = (H.CODE / 'run_select_trailer.ps1').read_text()
        self.assertIn('"--which","trailer"', s)
        self.assertIn('hparams_TRAILER.json', s)
        chk = (H.CODE / 'run_check_da2.ps1').read_text()
        self.assertIn('@("e2","e3","e4","trailer","ncdlr","ovanet")', chk)


if __name__ == '__main__':
    unittest.main()
