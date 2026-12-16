"""mcc5-dev-A (register_mcc5_dev_a.md): frozen methods v1 / v2 / v3 on MCC5 3000 -> 2000 rpm, seeds 0-9, plus the
mechanism numbers of the v3 round-1 correction (as v3-mech/mech_v3.py). Only change: v33.load -> data_mcc5.load."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/v91', '/projects/sandbox/mcc5'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v33, torch                                     # noqa: E402
import data_mcc5 as D                                          # noqa: E402

OUT = '/projects/sandbox/mcc5/dev_a/runs'


def mech(d, seed):
    import v91
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res, _, info = v41.method_v1_full(*X3, d, seed)
    pa = info['pa']
    _, _, _, ch = v91.sr(X3, d, res, info, seed)
    isk = np.isin(d['ya'], d['known'])
    pk = pa < 100
    return dict(n=len(pa), n_pk=int(pk.sum()), n_err=int((pk & ~isk).sum()), n_ch=int(ch.sum()),
                ch_unk=int((ch & ~isk).sum()), ch_known=int((ch & isk).sum()), n_true_known_in_pk=int((pk & isk).sum()))


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    v33.load = D.load
    import v110
    t0 = time.time()
    d = D.load(sp)
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o2, _ = v41.run_job(sp, seed, d=d)
    o3 = v110.run_job(sp, seed, ('RL-1',))
    assert o3['round0'] == o2['round0']['eval']
    m = mech(d, seed)
    assert abs(m['n_ch'] / m['n'] - o3['RL-1']['rounds'][0]['changed_frac']) < 1e-12
    out = dict(split=sp, seed=seed, v1=o2['round0']['eval'], v1_diag={k: o2['round0']['diag'][k] for k in
                                                                    ('purity', 'auroc_e', 'n_unknown_cat', 'rho_s')},
               v2=o2['PL-cat']['final_eval'], v3=o3['RL-1']['final_eval'], v3_rounds=o3['RL-1']['rounds'], mech=m,
               t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in D.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
