"""Reproduction check: v40.method_v1 fed with method v1's own input x~ must give exactly v34-cs/runs K10.OT.eval
(and the same per-window predictions as cmp-cs-v1/method_v1_preds). Runs method v1 only (no encoder arm)."""
import json
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
import v40  # noqa: E402

rows = []
for sp in v40.SPL:
    d = v40.v33.load(sp)
    X3 = v40.v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    for seed in v40.SEEDS:
        r, final = v40.method_v1(*X3, d, seed)
        js = json.load(open(f'/projects/sandbox/v34-cs/runs/{sp}_s{seed}.json'))['K10']
        ref = js['OT']['eval']
        keys = [k for k in ref]
        exact = all(r['eval'][k] == ref[k] for k in keys)
        cp = np.load(f'/projects/sandbox/cmp-cs-v1/method_v1_preds/{sp}_s{seed}/pred_cmp.npz')
        rows.append(dict(split=sp, seed=seed, exact_all_eval_keys=exact,
                         max_abs_diff=max(abs(r['eval'][k] - ref[k]) for k in keys),
                         purity_equal=r['diag']['purity'] == js['purity'],
                         e_equal=np.array_equal(np.array(r['diag']['e']), np.array(js['e'])),
                         preds_equal_cmp_v1=bool(np.array_equal(final, cp['final']))))
        print(rows[-1], flush=True)
ok = all(r['exact_all_eval_keys'] and r['purity_equal'] and r['e_equal'] and r['preds_equal_cmp_v1'] for r in rows)
json.dump(dict(all_exact=ok, rows=rows), open('/projects/sandbox/v40-cs/repro_check.json', 'w'), indent=1)
print('ALL EXACT:', ok)
