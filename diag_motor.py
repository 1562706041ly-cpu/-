"""A2 diagnostics (descriptive): rerun v2 + PLcat on the motor (2000 -> 1000 / 3000, R0-R5, seeds 0-2) and save the
representations (hand = v2's [x~, z~_MLP], cat = PLcat [x~, z~_CNN]) in the layout of ac-dev/runs_a.
Code path identical to run_motor.py (checked: v2 final and A-cat final equal runs_confirm)."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, '/projects/sandbox/ac-dev', '/projects/sandbox/cnn-enc'):
    sys.path.insert(0, p)
OUT = f'{HERE}/runs_diag'


def job(a):
    target, sp, seed = a
    import torch
    torch.set_num_threads(1)
    import data_motor as DM
    DM.UNSEALED['ok'] = True
    import common_ac as C, cnn_arms as A, run_a as RA, run_motor as RM
    from common_ac import v41, v40, v33, v34, KMeans
    t0 = time.time()
    d = DM.load(sp, target)
    r = C.run_v2(d, seed, C.method_orig)
    final, pa = r['final'], r['info']['pa']
    W = DM.windows(sp, target)
    K_u = v41.K - len(r['res']['diag']['vmap'])
    _, S3 = RA.arm_pl_rep(RM.Shim(A, v40, torch), v41, v40, v33, torch, d, W, seed, 'cat')
    fA, _, _ = RA.regroup(S3, d, final, pa, K_u, seed, v33, v34, KMeans)
    ref = np.load(f'{HERE}/runs_confirm/{target}_{sp}_s{seed}.npz')
    assert np.array_equal(ref['v2'], final) and np.array_equal(ref['A_cat'], fA)
    npz = dict(final_v2=final, pa_v2=pa, ye=d['ye'], ya=d['ya'], ys=d['ys'], lab=d['lab'], K_u=K_u)
    for key, R in (('hand', r['S3']), ('cat', S3)):
        for i, part in enumerate('sae'):
            npz[f'R_{key}_{part}'] = np.asarray(R[i], np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f'{OUT}/{target}_{sp}_s{seed}.npz', **npz)
    return target, sp, seed, round(time.time() - t0)


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(t, sp, s) for s in (0, 1, 2) for t in (1000, 3000) for sp in ('R0', 'R1', 'R2', 'R3', 'R4', 'R5')]
    a, b = (int(v) for v in sys.argv[1].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.npz')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for res in p.imap_unordered(job, todo):
            print(*res, time.strftime('%H:%M:%S'), flush=True)
