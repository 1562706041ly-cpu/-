"""bl3 sandbox evaluator: pred_cmp.npz -> 5 metrics with the common evaluator (evaluate_cmp.evaluate_final); checks that
pool_index_eval equals the package T_eval rows. Usage: python eval_bl3.py <runs folder> <out json>"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools'); sys.path.insert(0, '/projects/sandbox/v34-cs')
sys.path.insert(0, '/projects/sandbox/v33-cs'); sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
import evaluate_cmp as EV
PK = {'g3000to': '/projects/sandbox/r1/data/ab_gearm.npz', '2000to': '/projects/sandbox/ab-gpu/data/ab_motor.npz',
      'h40to': '/projects/sandbox/r1/data/ab_hust.npz'}
Z = {k: np.load(v) for k, v in PK.items()}
out = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'BL3_*', 'pred_cmp.npz'))):
    z = np.load(p)
    tag = os.path.basename(os.path.dirname(p)); m, rest = tag.split('_', 2)[1], tag.split('_', 2)[2]
    u, seed = rest.rsplit('_s', 1)
    P = next(v for k, v in Z.items() if u.startswith(k))
    e, ye = P[f'{u}|e'], P[f'{u}|ye']
    assert np.array_equal(z['pool_index_eval'], e), tag
    ev = EV.evaluate_final(z['final'], ye, [0, 1], [2, 3, 4], int(z['n_unknown_cat']), str(z['clu_status']))
    out.append(dict(method=m.lower(), unit=u, seed=int(seed), **{k: ev[k] for k in EV.METRICS}, clu_status=ev['clu_status']))
json.dump(out, open(sys.argv[2], 'w'), default=float, indent=0)
print(len(out), 'runs evaluated')
