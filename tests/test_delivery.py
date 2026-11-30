import hashlib
import py_compile
import re
import unittest

import helpers_synth as H

CODE = H.CODE


class TestDelivery(unittest.TestCase):
    def test_unchanged_da_v1_files(self):
        want = {'m2_paderborn_kr.py': 'e86d3c0e737616eeb948e59e7941b67c1c8514c6995af7f170fd2bc991383005',
                'kr_modules.py': '7dfe0e59aed59963b03386fd78a0d00ef4966d2d776d6846112385f1b88a303f',
                'gpu_runtime.py': 'ea887065b94e6c07692121bbd249012d36b808ebc914283050afc9d52d075046'}
        for f, h in want.items():
            self.assertEqual(hashlib.sha256((CODE / f).read_bytes()).hexdigest(), h, f)

    def test_ps1_ascii_and_settings(self):
        for p in sorted(CODE.glob('*.ps1')):
            raw = p.read_bytes()
            raw.decode('ascii')
            txt = raw.decode('ascii')
            self.assertEqual(txt.count('{'), txt.count('}'), p.name)
            self.assertEqual(txt.count('('), txt.count(')'), p.name)
            self.assertIn('$ErrorActionPreference = "Continue"', txt, p.name)
        common = (CODE / 'da2_common.ps1').read_text()
        self.assertIn('$env:PUMP_DEVICE = "cuda"', common)
        self.assertIn('BelowNormal', common)
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            self.assertIn(f'$env:{k} = "2"', common)
        for name in ('run_check_da2.ps1', 'run_select_etf.ps1', 'run_batch_etf.ps1'):
            t = (CODE / name).read_text()
            self.assertIn('da2_common.ps1', t); self.assertIn('Set-DaEnv', t)
        self.assertIn('Test-Gate', (CODE / 'run_batch_etf.ps1').read_text())
        self.assertIn('check_PASS.txt', common)
        self.assertIn('invalid_runs_A2_1.csv', common)

    def test_unbuffered_python_logs_and_failed_result_handling(self):
        common = (CODE / 'da2_common.ps1').read_text()
        self.assertIn('$env:PYTHONUNBUFFERED = "1"', common)                      # redirected logs are written line by line
        body = common[common.index('function Invoke-Run'):]
        self.assertEqual(body.count('Move-FailedResult $Root $Tag (Get-InvalidCount $Tag)'), 3)   # exit code, non-finite, check failed
        for reason in ('"exit_code_$LASTEXITCODE"', '"nonfinite_in_log"', '"result_check_failed"'):
            line = [ln for ln in body.splitlines() if reason in ln][0]
            self.assertIn('Add-Invalid', line); self.assertIn('Move-FailedResult', line)
        self.assertIn('"_failed"', common)

    def test_wording_about_reading_x_val(self):
        for name in ('da_common.py', 'etf_da.py'):
            t = (CODE / name).read_text(encoding='utf-8')
            self.assertNotIn('Nothing in this file reads T_eval', t)
            self.assertNotIn('T_eval is read only in the final evaluation', t)
        self.assertIn('cannot be read partially', (CODE / 'da_common.py').read_text(encoding='utf-8'))

    def test_no_l_new_and_no_dataloader_workers(self):
        for p in list(CODE.glob('*.py')) + list(CODE.glob('*.ps1')):
            if p.name in ('m2_paderborn_kr.py',):
                continue
            t = p.read_text(encoding='utf-8')
            self.assertIsNone(re.search(r'l_new|L_new', t), p.name)
            self.assertIsNone(re.search(r'num_workers|DataLoader', t), p.name)

    def test_no_em_dash(self):
        for p in list(CODE.glob('*.py')) + list(CODE.glob('*.ps1')) + list((CODE / 'tests').glob('*.py')):
            if p.name == 'm2_paderborn_kr.py':
                continue
            self.assertNotIn('\u2014', p.read_text(encoding='utf-8'), p.name)

    def test_py_compile(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as td:
            for p in list(CODE.glob('*.py')) + list((CODE / 'tests').glob('*.py')):
                py_compile.compile(str(p), cfile=os.path.join(td, p.name + 'c'), doraise=True)

    def test_manifest_lists_current_files_when_present(self):
        import json
        m = CODE / 'code_manifest_A2_1.json'
        if not m.exists():
            self.skipTest('manifest not written yet (make_manifest.py runs when the code is frozen)')
        files = json.loads(m.read_text())['files']
        for n, h in files.items():
            self.assertEqual(hashlib.sha256((CODE / n).read_bytes()).hexdigest(), h, n)


if __name__ == '__main__':
    unittest.main()
