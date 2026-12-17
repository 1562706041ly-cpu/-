"""register_mt.md: frozen methods v1 / v2 / v3 on the 4 extra transfer tasks, seeds 0-9.
loadmt = v33.load with the data-cs-mt split (same 222 frozen features, LOGSET, per-domain standardisation).
Usage: python run_mt.py [a:b]   (job slice; finished jobs are skipped)"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v33, torch                                     # noqa: E402

OUT = '/projects/sandbox/data-cs-mt/runs'
TASKS = ('50to100', '75to100', '50to75', '75to50')
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
_F = np.load('/projects/sandbox/data-cs-mt/features_mt.npz')
CUR = {}


def loadmt(sp):
    import baseline as BL                                      # frozen kept / LOGSET / names
    task = CUR['task']
    s = np.load(f'/projects/sandbox/data-cs-mt/splits/mt_{task}_{sp}.npz')
    si, ti, part = s['src'], s['tgt'], s['part_tgt']
    assert list(_F['names']) == list(BL.names)
    assert np.all(_F['record_key'][si] == s['meta_src']['record']) and np.all(_F['record_key'][ti] == s['meta_tgt']['record'])
    cols = [list(_F['names']).index(n) for n in BL.kept]
    X = _F['F'][:, cols].copy()
    for j, n in enumerate(BL.kept):
        if n in BL.LOGSET:
            assert (X[np.concatenate([si, ti]), j] > 0).all(), n
            X[:, j] = np.log(np.maximum(X[:, j], 1e-300))
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=s['y_src'], lab=s['lab_src'],
                ya=s['y_tgt'][part == 0], ye=s['y_tgt'][part == 1], inst_s=s['meta_src']['installation'],
                known=[0, 1], unknown=[2, 3, 4])


def job(a):
    task, sp, seed = a
    torch.set_num_threads(1)
    CUR['task'] = task
    v33.load = loadmt
    import v110
    t0 = time.time()
    d = loadmt(sp)
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o2, preds = v41.run_job(sp, seed, d=d)
    o3 = v110.run_job(sp, seed, ('RL-1',))
    assert o3['round0'] == o2['round0']['eval']
    out = dict(task=task, split=sp, seed=seed, v1=o2['round0']['eval'], v2=o2['PL-cat']['final_eval'],
               v3=o3['RL-1']['final_eval'], v3_rounds=o3['RL-1']['rounds'],
               v1_n_unknown_cat=o2['round0']['diag']['n_unknown_cat'], t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/{task}_{sp}_s{seed}_preds.npz', v1=preds['r0_final'], v2=preds['PL-cat_r3_final'], ye=d['ye'])
    json.dump(out, open(f'{OUT}/{task}_{sp}_s{seed}.json', 'w'), default=float)
    return task, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(t, sp, s) for t in TASKS for sp in SPL for s in range(10)]
    if len(sys.argv) > 1:
        a, b = (int(v) for v in sys.argv[1].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
