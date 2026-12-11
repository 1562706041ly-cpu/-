"""pu-v1 methods v1 and v2 (frozen code, read-only imports) on the Paderborn splits. One job = (split, seed)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
sys.path.insert(0, '/projects/sandbox/pu-v1')
import v41                                       # noqa: E402
import pu_data as PD                             # noqa: E402

OUT = '/projects/sandbox/pu-v1/runs'


def job(args):
    sp, seed = args
    v41.torch.set_num_threads(1)
    v41.ARMS = {'PL-cat': (False, 'cat')}        # method v2 only
    d = PD.load(sp)
    for k in ('Xs', 'Xa', 'Xe'):
        assert np.isfinite(d[k]).all()
    t0 = time.time()
    out, preds = v41.run_job(sp, seed, d=d)
    res = dict(split=sp, seed=seed, v1=out['round0']['eval'], v2=out['PL-cat']['final_eval'],
               v1_n_unknown_cat=out['round0']['diag']['n_unknown_cat'], t=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/{sp}_s{seed}_preds.npz', v1=preds['r0_final'], v2=preds['PL-cat_r3_final'], ye=d['ye'])
    json.dump(res, open(f'{OUT}/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, res['t']


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in PD.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_s{x[1]}.json')]
    if len(sys.argv) > 1:
        a, b = (int(v) for v in sys.argv[1].split(':')); todo = todo[a:b]
    with mp.get_context('spawn').Pool(6) as p:
        for sp, s, t in p.imap_unordered(job, todo):
            print(sp, s, f'{t:.0f}s', flush=True)
