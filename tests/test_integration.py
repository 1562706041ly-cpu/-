"""Tests on the real v2 split file (skipped when it is not available; set DA_TEST_DATA to the file)."""
import json
import os
import shutil
import subprocess
import sys
import contextlib
import tempfile
import unittest

import helpers_synth as H
import numpy as np

import da_common as DC

DATA = H.real_data()


@unittest.skipIf(DATA is None, 'real split file not available (DA_TEST_DATA)')
class TestRealData(unittest.TestCase):
    def test_balanced_labels_reproduce_e0p_labeled_idx(self):
        """Same seed and data: da_common.balanced_labels == labeled_idx written by the unchanged m2_paderborn_kr.py (E0')."""
        with H.TempDir() as td:
            for f in ('m2_paderborn_kr.py', 'kr_modules.py', 'gpu_runtime.py'):
                shutil.copy(H.CODE / f, td)
            env = dict(os.environ, PUMP_DEVICE='cpu', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
            cmd = [sys.executable, os.path.join(td, 'm2_paderborn_kr.py'), '--data', str(DATA), '--known', '0,1', '--unknown', '2,3,4',
                   '--steps', '12', '--warmup', '4', '--sup-steps', '4', '--device', 'cpu', '--k-score', 'denergy', '--energy-T', '0.05',
                   '--unk-init', 'kr', '--known-subcenters', '2', '--guard-expand', '0.2', '--label-balance-key', 'train_installation',
                   '--label-record-key', 'train_measurement', '--record-key', 'train_installation', '--refresh-every', '4',
                   '--gate-gamma', '2', '--input', 'spec', '--norm', 'window', '--mode', 'generic', '--contrast', 'plain',
                   '--vmd-bank', 'none', '--known-guard', '0.4', '--guard-group-key', 'train_installation', '--use-adapt',
                   '--eval-part', 'T_eval', '--tag', 'lab_check', '--seeds', '0,1']
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            with open(os.path.join(td, 'runs_paderborn', 'lab_check', 'results_exp2.json'), encoding='utf-8') as fh:
                res = json.load(fh)
            b = DC.bundle_from_npz(DATA, need_pool=False)
            for seed in (0, 1):
                rng = np.random.default_rng(seed)
                lab = DC.balanced_labels(rng, [0, 1], b.meta['train_installation'], b.meta['train_measurement'], b.y_src)
                self.assertEqual(lab.tolist(), res[f'PADERBORN_seed{seed}']['labeled_idx'])
            self.assertEqual(res['PADERBORN_seed0']['n_unlabeled'], b.n_src + b.n_adapt - len(lab))

    def test_e4_real_split_short_run_writes_summarizable_json(self):
        import etf_da
        with H.TempDir() as td, contextlib.ExitStack() as es:     # es exits first: bank mapping is released before the dir is deleted
            bank = os.path.join(td, 'bank.npy')
            import helpers_synth
            with np.load(DATA) as dz:
                L_real, val_part = dz['X_train'].shape[-1], dz['val_part']
            # synthetic bank with the real pool indices (L = 2048): only built here, never shipped
            helpers_synth.L = L_real
            helpers_synth.make_bank(DATA, bank, M=3)
            vmd = es.enter_context(etf_da.VmdBank(bank))
            b = DC.bundle_from_npz(DATA)
            res, _ = etf_da.run_etf(b, etf_da.EtfConfig.smoke('e4', 30), 0, vmd, log=lambda *_: None)
            DC.write_results(td, {'PADERBORN_seed0': res})
            with open(os.path.join(td, 'results_exp2.json'), encoding='utf-8') as fh:
                r = json.load(fh)['PADERBORN_seed0']
            self.assertEqual(r['n_val'], int((val_part == 1).sum()))
            for k in ('H', 'known_acc', 'unk_recall'):
                self.assertIn(k, r['openset']['V'])
            self.assertIn('nmi', r['M2_GCD+半监督KMeans']['V'])
            helpers_synth.L = 256


if __name__ == '__main__':
    unittest.main()
