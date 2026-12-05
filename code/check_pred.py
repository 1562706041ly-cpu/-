"""Technical check of one cmp-cs-v1 run (no metric is computed): pred_cmp.npz and run_info.json exist and are well formed,
the T_eval order equals the split file, the run used the expected data file and schedule.

  python check_pred.py --root runs_cmp --tag CMP_E0P_C1_folda_s0 --data <dir>/cs_C1_folda_f16.npz --method e0p [--smoke]
Exit code 0 = OK, 1 = problem (printed).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--method', required=True)
ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()


def fail(msg):
    print(f'CHECK FAIL {a.tag}: {msg}')
    sys.exit(1)


d = Path(a.root) / a.tag
if not (d / 'pred_cmp.npz').exists():
    fail('pred_cmp.npz missing')
if not (d / 'run_info.json').exists():
    fail('run_info.json missing')
info = json.loads((d / 'run_info.json').read_text(encoding='utf-8'))
z = np.load(str(d / 'pred_cmp.npz'), allow_pickle=False)
s = np.load(a.data, allow_pickle=False)
part = np.asarray(s['part_tgt']).astype(int)
pool = np.asarray(s['meta_tgt']['pool_index'])[part == 1]
for k in ('final', 'pool_index_eval', 'method', 'seed', 'n_unknown_cat', 'clu_status'):
    if k not in z.files:
        fail(f'key {k} missing')
if str(z['method']) != a.method or info.get('method') != a.method:
    fail(f'method {z["method"]} / {info.get("method")} != {a.method}')
if not np.array_equal(np.asarray(z['pool_index_eval']), pool):
    fail('T_eval pool_index differs from the split file')
f = np.asarray(z['final'])
n_unk = int(z['n_unknown_cat'])
if len(f) != len(pool):
    fail(f'{len(f)} predictions for {len(pool)} T_eval windows')
valid = np.isin(f, [0, 1]) | ((f >= 100) & (f < 100 + max(n_unk, 1)))
if not valid.all():
    fail(f'invalid categories {np.unique(f[~valid])[:10]}')
for k in z.files:
    if k.startswith('final_'):
        g = np.asarray(z[k])
        if len(g) != len(pool) or not (np.isin(g, [0, 1]) | (g >= 100)).all():
            fail(f'{k} malformed')
if bool(a.smoke) != (int(info.get('smoke_steps', 0)) > 0):
    fail(f'smoke_steps={info.get("smoke_steps")} does not match --smoke={a.smoke}')
import hashlib
h = hashlib.sha256()
with open(a.data, 'rb') as fh:
    for b in iter(lambda: fh.read(1 << 22), b''):
        h.update(b)
if info.get('data_sha256') != h.hexdigest():
    fail('data sha256 in run_info.json differs from the data file')
if not np.isfinite(float(info.get('seconds', float('nan')))):
    fail('seconds not finite')
print(f'CHECK OK {a.tag}: {len(f)} T_eval predictions, {int((f >= 100).sum())} unknown, clu_status={z["clu_status"]}, '
      f'seconds={float(info["seconds"]):.1f}')
