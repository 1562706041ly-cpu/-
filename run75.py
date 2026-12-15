"""confirm-75 step 4: methods v1, v2, v3 (frozen code, read-only) on the 100 % -> 75 % splits, seeds 0-9.
load75 = v33.load with the data paths of data-cs75-v1 / feat-cs75-v1 (same feature list, LOGSET, standardisation)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/k-v1', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v33, torch                                     # noqa: E402

OUT = '/projects/sandbox/confirm75/runs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
_F = np.load('/projects/sandbox/feat-cs75-v1/features_cs75_v1.npz')


def load75(sp):
    import baseline as BL                                      # kept, LOGSET, names (frozen, from feat-cs-v1)
    s = np.load(f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz')
    ms, mt = s['meta_src'], s['meta_tgt']
    si, ti = ms['pool_index'], mt['pool_index']
    assert np.all(_F['record_key'][si] == ms['record']) and np.all(_F['record_key'][ti] == mt['record'])
    assert np.all(_F['domain'][si] == '100') and np.all(_F['domain'][ti] == '75')
    names = list(_F['names'])
    assert names == list(BL.names)
    part = s['part_tgt']
    cols = [names.index(n) for n in BL.kept]
    X = _F['F'][:, cols].copy()
    for j, n in enumerate(BL.kept):
        if n in BL.LOGSET:
            X[:, j] = np.log(X[:, j])
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    return dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=s['y_src'], lab=s['lab_src'],
                ya=s['y_tgt'][part == 0], ye=s['y_tgt'][part == 1], inst_s=ms['installation'],
                known=[int(k) for k in s['known_labels']], unknown=[int(k) for k in s['unknown_labels']])


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    v33.load = load75                                          # every frozen module reads data through v33.load
    import v110, kv1
    t0 = time.time()
    d = load75(sp)
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o2, _ = v41.run_job(sp, seed, d=d)
    o3 = v110.run_job(sp, seed, ('RL-1',))
    assert o3['round0'] == o2['round0']['eval']
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    ksens = {}
    for K in (8, 15, 20):
        _, pe, info = kv1.decide(*X3, d, seed, K)
        ksens[K] = v41.EV.evaluate_final(pe, d['ye'], d['known'], d['unknown'], info['n_unknown_cat'])
    out = dict(split=sp, seed=seed, v1=o2['round0']['eval'], v2=o2['PL-cat']['final_eval'], v3=o3['RL-1']['final_eval'],
               v3_rounds=o3['RL-1']['rounds'], v1_ksens=ksens, t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
