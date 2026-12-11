"""Technical check of one cmp-pu-v1 run (no metric): files exist, T_eval order equals the split file, smoke flag matches.
  python check_pred_pu.py --root runs_pu --tag PU_DCC_P1_folda_s0 --data <folder> --split P1_folda --method dcc [--smoke]"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
for k in ('--root', '--tag', '--data', '--split', '--method'):
    ap.add_argument(k, required=True)
ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()


def fail(m):
    print(f'CHECK FAIL {a.tag}: {m}'); sys.exit(1)


d = Path(a.root) / a.tag
if not (d / 'pred_cmp.npz').exists() or not (d / 'run_info.json').exists():
    fail('pred_cmp.npz or run_info.json missing')
info = json.loads((d / 'run_info.json').read_text(encoding='utf-8'))
z = np.load(str(d / 'pred_cmp.npz'), allow_pickle=False)
s = np.load(str(Path(a.data) / 'splits_pu_v1.npz'), allow_pickle=False)
te = np.asarray(s[f'{a.split}_te'])
if str(z['method']) != a.method or info.get('method') != a.method:
    fail('method mismatch')
if not np.array_equal(np.asarray(z['pool_index_eval']), te):
    fail('T_eval order differs from the split file')
f = np.asarray(z['final']); n = int(z['n_unknown_cat'])
if len(f) != len(te) or not (np.isin(f, [0, 1]) | ((f >= 100) & (f < 100 + max(n, 1)))).all():
    fail('malformed predictions')
if bool(a.smoke) != (int(info.get('smoke_steps', 0)) > 0):
    fail('smoke flag mismatch')
print(f'CHECK OK {a.tag}: {len(f)} T_eval predictions, {int((f >= 100).sum())} unknown, seconds={float(info["seconds"]):.1f}')
