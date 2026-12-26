"""k4 evaluator: pred_cmp.npz -> 5 metrics (evaluate_cmp.evaluate_final, known 0-3, unknown 4-5); T_eval order checked
against the index files. Usage: python eval_k4.py <runs folder> <out json>"""
import glob, json, os, sys
import numpy as np
for p in ('/projects/sandbox/cmp-cs-v1/sandbox_tools', '/projects/sandbox/v34-cs', '/projects/sandbox/v33-cs', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import evaluate_cmp as EV
out = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], 'K4_*', 'pred_cmp.npz'))):
    z = np.load(p); tag = os.path.basename(os.path.dirname(p)); _, m, rest = tag.split('_', 2); u, seed = rest.rsplit('_s', 1)
    s = np.load(f'/projects/sandbox/k4/idx/k4_{u}.npz'); part = s['part_tgt']
    assert np.array_equal(z['pool_index_eval'], s['tgt'][part == 1]), tag
    ev = EV.evaluate_final(z['final'], s['y_tgt'][part == 1], [0, 1, 2, 3], [4, 5], int(z['n_unknown_cat']), str(z['clu_status']))
    out.append(dict(method=m.lower(), unit=u, seed=int(seed), **{k: ev[k] for k in EV.METRICS}, clu_status=ev['clu_status']))
json.dump(out, open(sys.argv[2], 'w'), default=float, indent=0)
print(len(out), 'runs evaluated')
