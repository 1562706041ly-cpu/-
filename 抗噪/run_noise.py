import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/feat-cs-v1', '/projects/sandbox/cmp-feat'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/noise-cp/runs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']


def job(a):
    snr, sp, seed = a
    import baseline as BL
    z = np.load(f'/projects/sandbox/noise-cp/features_snr{snr:g}.npz')
    assert list(z['names']) == list(BL.names)
    for n in BL.LOGSET:
        assert (z['F'][:, BL.names.index(n)] > 0).all(), n
    BL.F_all[:] = z['F']
    import v41
    from v41 import v33, torch
    torch.set_num_threads(1)
    import feat_baselines as FB
    t0 = time.time()
    d = v33.load(sp)
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o, _ = v41.run_job(sp, seed, d=d)
    out = dict(snr=snr, split=sp, seed=seed, v1=o['round0']['eval'], v2=o['PL-cat']['final_eval'])
    for m in ('ovanet', 'dcc'):
        out[m] = FB.run_one(m, sp, '50', seed)
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/snr{snr:g}_{sp}_s{seed}.json', 'w'), default=float)
    return snr, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(s, sp, se) for s in (10.0, 6.0, 2.0, -2.0) for sp in SPL for se in (0, 1, 2)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/snr{x[0]:g}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, time.strftime('%H:%M:%S'), flush=True)
