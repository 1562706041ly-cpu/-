import json, os, sys, time
from types import SimpleNamespace
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/data-cs-mt', '/projects/sandbox/cmp-feat'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/data-cs-mt/runs_ss'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
def job(a):
    sp, seed = a
    import run_mt as RM
    RM.CUR['task'] = 'ss'
    out = {}
    if seed < 10:
        o = RM.job(('ss', sp, seed))
    if seed < 3:
        import feat_baselines as FB
        from v41 import v33
        d = RM.loadmt(sp)
        s = np.load(f'/projects/sandbox/data-cs-mt/splits/mt_ss_{sp}.npz')
        def load_cs(sp_, task):
            Xs, Xa, Xe = (np.asarray(x, np.float32) * np.float32(np.sqrt(d['Xs'].shape[1])) for x in v33.deshift(d['Xs'], d['Xa'], d['Xe']))
            FB._D['d'] = Xs.shape[1]
            part = s['part_tgt']
            return SimpleNamespace(name=f'ss_{sp}', known=[0, 1], unknown=[2, 3, 4], X_src=Xs, y_src=np.asarray(d['ys'], np.int64),
                                   lab_src=np.asarray(d['lab'], bool), lab_idx=np.where(d['lab'])[0].astype(int), meta_src=s['meta_src'],
                                   X_adapt=Xa, y_adapt=np.asarray(d['ya'], np.int64), X_eval=Xe, y_eval=np.asarray(d['ye'], np.int64),
                                   pool_src=s['meta_src']['pool_index'], pool_adapt=s['meta_tgt']['pool_index'][part == 0])
        FB.load_cs = load_cs
        out = {m: FB.run_one(m, sp, 'ss', seed) for m in FB.METHODS}
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(f'{OUT}/ss_{sp}_s{seed}.json', 'w'))
    return sp, seed
if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in SPL for s in range(10)]
    todo = [x for x in todo if not (os.path.exists(f'runs/ss_{x[0]}_s{x[1]}.json') and (x[1] >= 3 or os.path.exists(f'{OUT}/ss_{x[0]}_s{x[1]}.json')))]
    todo.sort(key=lambda x: x[1])
    print('todo', len(todo), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
