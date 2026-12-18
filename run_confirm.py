"""mcc5-confirm step 3 (register_mcc5_confirm.md, sha256 b4a1dd81...): frozen v1 / v2 / v3 / v3-W on 3000 -> 1000 rpm,
6 splits x seeds 0-9, run once. Only change: every frozen module reads data via data_mcc5.load(sp, target=1000)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/v110', '/projects/sandbox/v91', '/projects/sandbox/mcc5'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/mcc5/confirm/runs'


def job(a):
    sp, seed = a
    import v41
    from v41 import v33, torch
    import data_mcc5 as D
    torch.set_num_threads(1)
    load = lambda s: D.load(s, 1000)
    v33.load = load
    import v110, v3opt
    import run_mcc5_dev as RD
    t0 = time.time()
    d = load(sp)
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o2, preds = v41.run_job(sp, seed, d=d)
    o3 = v110.run_job(sp, seed, ('RL-1',))
    assert o3['round0'] == o2['round0']['eval']
    ow = v3opt.run_job(sp, seed, 'W', d)
    m3 = RD.mech(d, seed)
    out = dict(split=sp, seed=seed, v1=o2['round0']['eval'], v2=o2['PL-cat']['final_eval'], v3=o3['RL-1']['final_eval'],
               v3W=ow['final_eval'], v3_rounds=o3['RL-1']['rounds'], v3W_rounds=ow['rounds'], mech_v3=m3,
               v1_n_unknown_cat=o2['round0']['diag']['n_unknown_cat'], t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    SPL = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5']
    todo = [(sp, s) for sp in SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
