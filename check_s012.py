"""v41r pre-check: copied v41.py with seeds 0-2 must reproduce v41-cs/runs exactly.
Compares every JSON key except timing fields (t, t_total, torch_threads) with ==, and every npz array with
np.array_equal (same dtype). Also checks round0 (method v1) against frozen v34-cs K10.OT.eval."""
import json
import sys
import numpy as np

sys.dont_write_bytecode = True
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
A, B = '/projects/sandbox/v41-cs/runs', '/projects/sandbox/v41r-cs/check_s012/runs'
SKIP = {'t', 't_total', 'torch_threads'}


def diff(x, y, path=''):
    out = []
    if isinstance(x, dict):
        if set(x) != set(y):
            return [f'{path}: keys differ']
        for k in x:
            if path == '' and k in SKIP:
                continue
            out += diff(x[k], y[k], f'{path}.{k}')
    elif isinstance(x, list):
        if len(x) != len(y):
            return [f'{path}: len differ']
        for i, (a, b) in enumerate(zip(x, y)):
            out += diff(a, b, f'{path}[{i}]')
    else:
        if not (x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y))):
            out.append(f'{path}: {x} != {y}')
    return out


res, allok = {}, True
for sp in SPL:
    for s in (0, 1, 2):
        ja, jb = (json.load(open(f'{d}/{sp}_s{s}.json')) for d in (A, B))
        dj = diff(ja, jb)
        na, nb = (np.load(f'{d}/{sp}_s{s}_preds.npz') for d in (A, B))
        dn = [k for k in na.files if k not in nb.files or na[k].dtype != nb[k].dtype or not np.array_equal(na[k], nb[k])]
        dn += [k for k in nb.files if k not in na.files]
        v1 = json.load(open(f'/projects/sandbox/v34-cs/runs/{sp}_s{s}.json'))['K10']['OT']['eval']
        v1ok = all(jb['round0']['eval'][m] == v1[m] for m in v1)
        ok = not dj and not dn and v1ok
        allok &= ok
        res[f'{sp}_s{s}'] = dict(json_diffs=dj[:5], n_json_diffs=len(dj), npz_diffs=dn, n_npz_arrays=len(na.files),
                                 round0_eq_frozen_v34=v1ok,
                                 final_H={a: jb[a]['final_eval']['H'] for a in ('PL-cat', 'PL-HN-cat', 'PL-z')}, exact=ok)
        print(sp, s, 'exact' if ok else 'DIFF', len(dj), dn, v1ok)
res['all_exact'] = bool(allok)
json.dump(res, open('/projects/sandbox/v41r-cs/check_s012.json', 'w'), indent=1)
print('ALL EXACT:', allok)
