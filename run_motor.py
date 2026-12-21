"""ac-motor confirmation (register_ac_motor.md section 5), run ONCE after unsealing.
Methods frozen in development: v1, v2 (frozen), A-cat (= v2 decision + regrouping of v2's unknown windows in the
PLcat representation; ac-dev/summary_a.txt). C was not adopted (ac-dev/summary_c.txt) and is not run.
Jobs: target 1000 / 3000, splits R0-R5; seeds 0-2: v1, v2, A-cat (CNN = SpecEnc with 3 input channels);
seeds 3-9: v1, v2 only.
Usage: python run_motor.py UNSEAL [a:b]   (6 processes, 1 thread; finished jobs skipped)
       python run_motor.py SMOKE          (source = target = 2000 rpm, 5 training steps; numbers meaningless)"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, '/projects/sandbox/ac-dev', '/projects/sandbox/cnn-enc'):
    sys.path.insert(0, p)
OUT = f'{HERE}/runs_confirm'


class Shim:
    """cnn_arms.new_enc / emb3 with the number of input channels taken from the windows (3 for the motor)."""
    def __init__(self, A, v40, torch):
        self.A, self.v40, self.torch = A, v40, torch

    def new_enc(self, d, W, seed):
        self.torch.manual_seed(seed)
        mu, sd = self.v40.spec_stats(np.concatenate([W['s'][d['lab']], W['a']]))
        return self.A.AugEnc(self.v40.SpecEnc(W['s'].shape[1], mu, sd))

    def emb3(self, enc, W):
        return self.A.emb3(enc, W)


def job(a):
    target, sp, seed, mode = a
    import torch
    torch.set_num_threads(1)
    import data_motor as DM
    DM.UNSEALED['ok'] = mode == 'UNSEAL'
    import common_ac as C
    import cnn_arms as A
    import run_a as RA
    from common_ac import v41, v40, v33, v34, KMeans
    if mode == 'SMOKE':
        v41.STEPS = 5
    t0 = time.time()
    d = DM.load(sp, target)
    r = C.run_v2(d, seed, C.method_orig)
    final, pa = r['final'], r['info']['pa']
    out = dict(target=target, split=sp, seed=seed, n_s=len(d['ys']), n_a=len(d['ya']), n_e=len(d['ye']))
    out['v1'] = C.metrics(r['v1_final'], d['ye'], d['known'], d['unknown'], r['v1_info']['n_unk'])
    out['v2'] = C.metrics(final, d['ye'], d['known'], d['unknown'], r['info']['n_unk'])
    npz = dict(v1=r['v1_final'], v2=final, ye=d['ye'])
    if seed <= 2:
        W = DM.windows(sp, target)
        assert len(W['s']) == len(d['ys']) and len(W['a']) == len(d['ya']) and len(W['e']) == len(d['ye'])
        K_u = v41.K - len(r['res']['diag']['vmap'])
        ev, S3 = RA.arm_pl_rep(Shim(A, v40, torch), v41, v40, v33, torch, d, W, seed, 'cat')
        fA, n_unk, info = RA.regroup(S3, d, final, pa, K_u, seed, v33, v34, KMeans)
        out['PLcat_own'] = ev
        out['A-cat'] = C.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        out['A-cat_info'] = info
        for m in ('acc_known', 'rec_unknown', 'H'):
            assert out['A-cat'][m] == out['v2'][m], m
        npz['A_cat'] = fA
    out['t'] = time.time() - t0
    o = OUT if mode == 'UNSEAL' else f'{HERE}/smoke_confirm'
    os.makedirs(o, exist_ok=True)
    np.savez_compressed(f'{o}/{target}_{sp}_s{seed}.npz', **npz)
    json.dump(out, open(f'{o}/{target}_{sp}_s{seed}.json', 'w'), default=float)
    return target, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    mode = sys.argv[1]
    assert mode in ('UNSEAL', 'SMOKE')
    if mode == 'SMOKE':
        print(job((2000, 'R0', 0, 'SMOKE')), job((2000, 'R3', 5, 'SMOKE')))
        sys.exit()
    SPL = ['R0', 'R1', 'R2', 'R3', 'R4', 'R5']
    todo = [(t, sp, s, mode) for s in (0, 1, 2) for t in (1000, 3000) for sp in SPL] + \
           [(t, sp, s, mode) for s in range(3, 10) for t in (1000, 3000) for sp in SPL]
    if len(sys.argv) > 2:
        a, b = (int(v) for v in sys.argv[2].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for res in p.imap_unordered(job, todo):
            print(*res, time.strftime('%H:%M:%S'), flush=True)
