"""analyze_da2.py and summarize_da2.py: A2 section 1 numbers from results_da1/summary_da1.csv, P1 / P2 decision logic on
synthetic tables, complete case vs sensitivity (invalid = 0), and the reader of results_exp2.json files."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import helpers_synth as H

import analyze_da2 as A
import summarize_da2 as S

CODE = H.CODE
DA1 = CODE / 'results_da1' / 'summary_da1.csv'


def synth_rows(method, value_fn, rule='x', primary=1):
    rows = []
    for c, f in A.SPLITS:
        for s in A.SEEDS:
            v = value_fn(c, f, s)
            rows.append(dict(tag=A.tag_of(method, c, f, s), method=method, combo=c, fold=f, seed=s, rule=rule, primary=primary,
                             **{m: v.get(m, v['H']) for m in A.METRICS}))
    return rows


class TestDa1Reproduction(unittest.TestCase):
    def test_file_hash(self):
        self.assertEqual(A.sha256(DA1), A.DA1_SHA256)

    def test_a2_section1_numbers(self):
        rows = A.load_rows(str(DA1), None)
        res = A.analyse(rows, set(), False)
        self.assertAlmostEqual(res['descriptive']['E0']['H'], 0.651, delta=0.0005)
        self.assertAlmostEqual(res['descriptive']["E0'"]['H'], 0.665, delta=0.0005)
        self.assertAlmostEqual(res['descriptive']['E0']['KNO'], 0.830, delta=0.0005)
        self.assertAlmostEqual(res['descriptive']["E0'"]['UNK'], 0.632, delta=0.0005)
        self.assertAlmostEqual(res['descriptive']["E0'"]['unk_cluster_acc'], 0.500, delta=0.0005)
        c = [x for x in res['comparisons'] if x['a'] == "E0'" and x['b'] == 'E0' and x['metric'] == 'H'][0]
        self.assertAlmostEqual(c['mean_diff'], 0.014, delta=0.0005)
        self.assertAlmostEqual(c['ci_lo'], -0.041, delta=0.003)
        self.assertAlmostEqual(c['ci_hi'], 0.061, delta=0.003)
        self.assertEqual((c['higher'], c['n_pairs']), (13, 18))
        self.assertNotIn('P1', res)

    def test_wrong_hash_stops(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 's.csv')
            with open(DA1) as fi, open(p, 'w') as fo:
                fo.write(fi.read().replace('0.5', '0.6', 1))
            with self.assertRaises(SystemExit):
                A.load_rows(p, None)

    def test_cli_runs(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            r = subprocess.run([sys.executable, str(CODE / 'analyze_da2.py'), '--summary', os.path.join(td, 'none.csv'),
                                '--invalid', os.path.join(td, 'none.csv'), '--out', os.path.join(td, 'a.txt'),
                                '--json', os.path.join(td, 'a.json')], cwd=td, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(os.path.join(td, 'a.txt'), encoding='utf-8') as fh:
                txt = fh.read()
            self.assertRegex(txt, r"E0' +- E0 +H +\+0\.014 \[-0\.041, \+0\.061\] higher 13/18")
            with open(os.path.join(td, 'a.json')) as fh:
                js = json.load(fh)
            self.assertEqual(js['inputs']['da1_sha256'], A.DA1_SHA256)


class TestDecisionRules(unittest.TestCase):
    base = staticmethod(lambda c, f, s: dict(H=0.6, unk_cluster_acc=0.5))

    def rows(self, e4_fn, e3_fn=None):
        r = synth_rows('E0p', self.base, 'ss_kmeans') + synth_rows('E4', e4_fn, 'rule_nearest_slot')
        r += synth_rows('E3', e3_fn or self.base, 'rule_kmeans')
        return r

    def test_p1_pass(self):
        res = A.analyse(self.rows(lambda c, f, s: dict(H=0.65 + 0.001 * s, unk_cluster_acc=0.6)), set())
        self.assertTrue(res['P1']['passed'])
        self.assertTrue(res['P2']['passed'])
        self.assertEqual(res['P1']['comparison']['higher'], 18)

    def test_p1_fails_on_count(self):
        # 11 of 18 runs higher by +0.1, 7 lower by -0.01: mean > 0 and CI ok in most resamples, but count < 12
        k = {'n': 0}

        def fn(c, f, s):
            k['n'] += 1
            return dict(H=0.7 if k['n'] <= 11 else 0.59, unk_cluster_acc=0.5)
        res = A.analyse(self.rows(fn), set())
        self.assertEqual(res['P1']['comparison']['higher'], 11)
        self.assertFalse(res['P1']['conditions']['higher_ge_12'])
        self.assertFalse(res['P1']['passed'])

    def test_p1_fails_on_ci(self):
        # 12 of 18 higher by a little, one split much lower: CI lower bound < -0.01
        def fn(c, f, s):
            if (c, f) == ('C3', 3):
                return dict(H=0.2, unk_cluster_acc=0.5)
            return dict(H=0.7 if s < 2 or (c, f) == ('C1', 1) else 0.59, unk_cluster_acc=0.5)
        res = A.analyse(self.rows(fn), set())
        cond = res['P1']['conditions']
        self.assertLess(res['P1']['comparison']['ci_lo'], -0.01)
        self.assertFalse(cond['ci_lo_gt_m001'])
        self.assertFalse(res['P1']['passed'])

    def test_p2_fails_on_h(self):
        # E4 clusters better than E3 but H is much worse: P2 must fail on the H condition
        res = A.analyse(self.rows(lambda c, f, s: dict(H=0.5, unk_cluster_acc=0.7)), set())
        self.assertTrue(res['P2']['conditions']['acc_mean_gt_0'])
        self.assertTrue(res['P2']['conditions']['acc_higher_ge_12'])
        self.assertFalse(res['P2']['conditions']['dH_ci_lo_gt_m002'])
        self.assertFalse(res['P2']['passed'])

    def test_p2_fails_on_acc(self):
        res = A.analyse(self.rows(lambda c, f, s: dict(H=0.6, unk_cluster_acc=0.5)), set())
        self.assertFalse(res['P2']['conditions']['acc_mean_gt_0'])
        self.assertTrue(res['P2']['conditions']['dH_ci_lo_gt_m002'])
        self.assertFalse(res['P2']['passed'])

    def test_primary_rule_used_and_kmeans_row(self):
        r = self.rows(lambda c, f, s: dict(H=0.7, unk_cluster_acc=0.6))
        r += synth_rows('E4', lambda c, f, s: dict(H=0.1, unk_cluster_acc=0.1), 'rule_kmeans', primary=0)
        res = A.analyse(r, set())
        self.assertTrue(res['P1']['passed'])
        self.assertAlmostEqual(res['descriptive']['E4']['H'], 0.7)
        self.assertAlmostEqual(res['descriptive']['E4[kmeans]']['H'], 0.1)
        self.assertTrue(any(c['a'] == 'E4[kmeans]' and c['b'] == "E0'" for c in res['comparisons']))

    def test_baseline_rows(self):
        r = self.rows(lambda c, f, s: dict(H=0.7, unk_cluster_acc=0.6))
        r += synth_rows('TRAILER', lambda c, f, s: dict(H=0.8, unk_cluster_acc=0.6), 'rule_nearest_slot')
        res = A.analyse(r, set())
        rows = {(c['a'], c['b'], c['metric']): c for c in res['comparisons']}
        self.assertAlmostEqual(rows[('E4', 'TRAILER', 'H')]['mean_diff'], -0.1)
        self.assertAlmostEqual(rows[('TRAILER', "E0'", 'H')]['mean_diff'], 0.2)
        self.assertTrue(res['P1']['passed'])          # baselines never change P1

    def test_complete_case_and_sensitivity(self):
        r = self.rows(lambda c, f, s: dict(H=0.7, unk_cluster_acc=0.6))
        drop = {A.tag_of('E4', 'C1', 1, s) for s in A.SEEDS} | {A.tag_of('E4', 'C2', 1, 0)}
        r = [x for x in r if x['tag'] not in drop]
        cc = A.analyse(r, drop, False)
        self.assertEqual(cc['n_runs']['E4'], 14)
        self.assertEqual(cc['P1']['comparison']['dropped_splits'], ['C1_fold1'])
        self.assertAlmostEqual(cc['P1']['comparison']['mean_diff'], 0.1)
        self.assertFalse(cc['P1']['complete_18_runs'])
        se = A.analyse(r, drop, True)
        self.assertEqual(se['n_runs']['E4'], 18)
        # split C1_fold1: 0 - 0.6; split C2_fold1: (0 + 0.7 + 0.7) / 3 - 0.6; others +0.1
        want = (-0.6 + (1.4 / 3 - 0.6) + 4 * 0.1) / 6
        self.assertAlmostEqual(se['P1']['comparison']['mean_diff'], want)
        self.assertEqual(se['P1']['comparison']['higher'], 14)

    def test_missing_not_invalid_is_not_zero(self):
        r = self.rows(lambda c, f, s: dict(H=0.7, unk_cluster_acc=0.6))
        r = [x for x in r if x['tag'] != A.tag_of('E4', 'C1', 1, 0)]
        se = A.analyse(r, set(), True)
        self.assertEqual(se['n_runs']['E4'], 17)

    def test_bootstrap_deterministic(self):
        d = [0.1, -0.2, 0.05, 0.3, 0.0, -0.1]
        self.assertEqual(A.bootstrap_ci(d), A.bootstrap_ci(d))
        lo, hi = A.bootstrap_ci([0.1] * 6)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.1)


class TestSummarize(unittest.TestCase):
    def _write(self, root, tag, main, sec, extra_da=True):
        o = dict(known_acc=0.8, unk_recall=0.6, H=0.69, known_recall_mean=0.79, known_false_unk=0.2)
        m2 = dict(all=0.5, old=0.7, new=0.4, nmi=0.3)
        v = {'n_val': 300, 'n_unlabeled': 1800, 'openset': {'V': o}, 'M2_GCD+半监督KMeans': {'V': m2}}
        if extra_da:
            v['da_v2'] = dict(main_rule=main, secondary_rule=sec)
            v['da_v2'][main] = dict(openset=o, M2=m2)
            if sec:
                v['da_v2'][sec] = dict(openset=dict(o, H=0.5), M2=dict(m2, new=0.1))
        os.makedirs(os.path.join(root, tag))
        with open(os.path.join(root, tag, 'results_exp2.json'), 'w', encoding='utf-8') as fh:
            json.dump({'PADERBORN_seed' + tag[-1]: v}, fh, ensure_ascii=False)

    def test_collect_and_analyse(self):
        with tempfile.TemporaryDirectory() as td:
            self._write(td, 'DA2_E4_C1_f1_seed0', 'rule_nearest_slot', 'rule_kmeans')
            self._write(td, 'DA2_E3_C1_f1_seed0', 'rule_kmeans', None)
            self._write(td, 'DA2_OVANET_C2_f3_seed1', 'rule_kmeans', None)
            self._write(td, 'DA1_E0p_C1_f1_seed0', None, None, extra_da=False)
            self._write(td, 'SMOKE_e4', 'rule_nearest_slot', None)
            rows = S.collect(td)
            self.assertEqual(len(rows), 5)
            e4 = [r for r in rows if r['method'] == 'E4']
            self.assertEqual(sorted((r['rule'], r['primary']) for r in e4), [('rule_kmeans', 0), ('rule_nearest_slot', 1)])
            sec = [r for r in e4 if not r['primary']][0]
            self.assertEqual((sec['H'], sec['unk_cluster_acc']), (0.5, 0.1))
            ov = [r for r in rows if r['method'] == 'OVANET'][0]
            self.assertEqual((ov['combo'], ov['fold'], ov['seed']), ('C2', 3, 1))
            out = os.path.join(td, 's.csv')
            with open(out, 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, S.COLS)
                w.writeheader()
                w.writerows(rows)
            allrows = A.load_rows(str(DA1), out)
            # the DA1_E0p row in summary_da2.csv duplicates a tag of summary_da1.csv: the A2 file wins
            self.assertEqual(sum(r['method'] == 'E0p' for r in allrows), 18)
            self.assertEqual(sum(r['method'] == 'E4' for r in allrows), 2)


if __name__ == '__main__':
    unittest.main()
