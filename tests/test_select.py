import json
import os
import contextlib
import tempfile
import unittest
from unittest import mock

import helpers_synth as H          # noqa: F401
import numpy as np

import da_common as DC
import etf_da
import select_hparams_etf as SH


class TestSelectionIsolation(unittest.TestCase):
    def test_runs_without_main_split_val_fields(self):
        """Only the train arrays of the split files are read: files without any X_val / val_* work, and a main split file
        that is absent (renamed away) does not matter."""
        with H.TempDir() as td, contextlib.ExitStack() as es:     # es exits first: bank mapping is released before the dir is deleted
            names = {}
            for combo, f in (('C1', 1),):
                p = os.path.join(td, f'motor2_100_ch1245_{combo}_fold{f}.npz')
                H.make_split(p, with_val=False, n_per=20)
                names[f'{combo}_f{f}'] = p
            bank = os.path.join(td, 'bank.npy')
            H.make_bank(p, bank)                                   # train-only bank (no val rows exist)
            vmd = es.enter_context(etf_da.VmdBank(bank))
            files = [(k, v) for k, v in names.items()]
            tiny_grid = DC.e4_grid()[:2]
            with mock.patch.object(DC, 'e4_grid', lambda: tiny_grid):
                out = SH.run_selection('e4', files, td, os.path.join(td, 'cache'), smoke_steps=12, vmd=vmd, log=lambda *_: None)
            self.assertTrue(out['smoke'])
            self.assertEqual(out['n_pseudo_splits'], 2)
            self.assertEqual(len(out['scores']), 2)
            self.assertEqual(out['selected_index'], DC.select_best(out['scores']))
            saved = json.load(open(os.path.join(td, 'hparams_E4.json')))
            self.assertEqual(saved['selected'], tiny_grid[saved['selected_index']])
            self.assertIn('m2_paderborn_kr.py', saved['code_sha256'])
            # resumable: a second call reads the cache (no new training) and gives the same scores
            with mock.patch.object(DC, 'e4_grid', lambda: tiny_grid), mock.patch.object(etf_da, 'run_etf', side_effect=AssertionError('retrained')):
                out2 = SH.run_selection('e4', files, td, os.path.join(td, 'cache'), smoke_steps=12, vmd=vmd, log=lambda *_: None)
            self.assertEqual(out['scores'], out2['scores'])

    def test_cache_is_not_reused_across_steps_smoke_or_code(self):
        with H.TempDir() as td, contextlib.ExitStack() as es:     # es exits first: bank mapping is released before the dir is deleted
            p = os.path.join(td, 'motor2_100_ch1245_C1_fold1.npz')
            H.make_split(p, with_val=False, n_per=20)
            bank = os.path.join(td, 'bank.npy')
            H.make_bank(p, bank)
            vmd = es.enter_context(etf_da.VmdBank(bank))
            files = [('C1_f1', p)]
            cache = os.path.join(td, 'cache')
            tiny_grid = DC.e4_grid()[:1]
            run = lambda **kw: SH.run_selection('e4', files, td, cache, vmd=vmd, log=lambda *_: None, **kw)
            with mock.patch.object(DC, 'e4_grid', lambda: tiny_grid):
                run(smoke_steps=12)
                ent = json.load(open(os.path.join(cache, 'e4', 'g00_C1_f1_r0.json')))
                self.assertTrue(ent['smoke']); self.assertEqual(ent['steps'], 12); self.assertEqual(len(ent['signature']), 64)
                with mock.patch.object(etf_da, 'run_etf', side_effect=AssertionError('retrained')):
                    run(smoke_steps=12)                                          # same signature: reused
                with self.assertRaisesRegex(RuntimeError, 'stale or foreign cache'):
                    run(smoke_steps=14)                                          # other step count
                with self.assertRaisesRegex(RuntimeError, 'stale or foreign cache'):
                    run(steps=12)                                                # a real run must not reuse a smoke entry
                with mock.patch.object(DC, 'code_hashes', lambda d=None: {'etf_da.py': 'x'}):
                    with self.assertRaisesRegex(RuntimeError, 'stale or foreign cache'):
                        run(smoke_steps=12)                                      # other code
                with self.assertRaisesRegex(RuntimeError, 'stale or foreign cache'):
                    SH.run_selection('e4', files, td, cache, smoke_steps=12, vmd=vmd, seed=1, log=lambda *_: None)   # other seed
                old = os.path.join(cache, 'e4', 'g00_C1_f1_r1.json')
                d = json.load(open(old)); d.pop('signature')
                json.dump(d, open(old, 'w'))
                with self.assertRaisesRegex(RuntimeError, 'stale or foreign cache'):
                    run(smoke_steps=12)                                          # entry without signature (older code)

    def test_split_file_names_are_explicit(self):
        fs = SH.split_files('/x')
        self.assertEqual([n for n, _ in fs], ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3'])
        self.assertTrue(all(p.name.startswith('motor2_100_ch1245_') for _, p in fs))


if __name__ == '__main__':
    unittest.main()
