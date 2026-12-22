"""a2-gear confirmation (register_a2_gear.md section 4), run ONCE after unsealing.
Methods: v1, v2 (frozen); A-cat (= ac-dev run_a.regroup in the PLcat representation); A2 (section 2: regroup v2's
unknown windows in hand = v2's [x~, z~_MLP] and in cat = PLcat [x~, z~_CNN]; use cat iff its number of groups
is smaller, else hand (= v2's grouping regrouped in hand)). Seeds 0-2: v1, v2, A-cat, A2 (CNN = SpecEnc, 6 input
channels); seeds 3-9: v1, v2.
Usage: python run_a2gear.py UNSEAL [a:b] | SMOKE"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, '/projects/sandbox/motor', '/projects/sandbox/ac-dev', '/projects/sandbox/cnn-enc'):
    sys.path.insert(0, p)
OUT = f'{HERE}/runs_a2gear'


def job(a):
    target, sp, seed, mode = a
    import torch
    torch.set_num_threads(1)
    import data_m as DM
    DM.UNSEALED['ok'] = mode == 'UNSEAL'
    import common_ac as C, cnn_arms as A, run_a as RA, run_motor as RM
    from common_ac import v41, v40, v33, v34, KMeans
    if mode == 'SMOKE':
        v41.STEPS = 5
    t0 = time.time()
    d = DM.load(sp, target)
    r = C.run_v2(d, seed, C.method_orig)
    final, pa = r['final'], r['info']['pa']
    M = lambda f, n: C.metrics(f, d['ye'], d['known'], d['unknown'], n)
    out = dict(target=target, split=sp, seed=seed, n_s=len(d['ys']), n_a=len(d['ya']), n_e=len(d['ye']))
    out['v1'] = M(r['v1_final'], r['v1_info']['n_unk'])
    out['v2'] = M(final, r['info']['n_unk'])
    npz = dict(v1=r['v1_final'], v2=final, ye=d['ye'])
    if seed <= 2:
        W = DM.windows(sp, target)
        assert len(W['s']) == len(d['ys']) and len(W['a']) == len(d['ya']) and len(W['e']) == len(d['ye'])
        K_u = v41.K - len(r['res']['diag']['vmap'])
        ev, S3 = RA.arm_pl_rep(RM.Shim(A, v40, torch), v41, v40, v33, torch, d, W, seed, 'cat')
        fC, gC, iC = RA.regroup(S3, d, final, pa, K_u, seed, v33, v34, KMeans)
        fH, gH, iH = RA.regroup(r['S3'], d, final, pa, K_u, seed, v33, v34, KMeans)
        use_cat = gC < gH
        f2, g2 = (fC, gC) if use_cat else (fH, gH)
        out['PLcat_own'] = ev
        out['A-cat'] = M(fC, gC)
        out['A-hand'] = M(fH, gH)
        out['A2'] = M(f2, g2)
        out['A2_choice'] = dict(use_cat=bool(use_cat), g_cat=int(gC), g_hand=int(gH), K_u=int(K_u))
        for arm in ('A-cat', 'A-hand', 'A2'):
            for m in ('acc_known', 'rec_unknown', 'H'):
                assert out[arm][m] == out['v2'][m], (arm, m)
        npz.update(A_cat=fC, A_hand=fH, A2=f2)
    out['t'] = time.time() - t0
    o = OUT if mode == 'UNSEAL' else f'{HERE}/smoke_a2gear'
    os.makedirs(o, exist_ok=True)
    np.savez_compressed(f'{o}/{target}_{sp}_s{seed}.npz', **npz)
    json.dump(out, open(f'{o}/{target}_{sp}_s{seed}.json', 'w'), default=float)
    return target, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    mode = sys.argv[1]
    assert mode in ('UNSEAL', 'SMOKE')
    if mode == 'SMOKE':
        print(job((3000, 'G0', 0, 'SMOKE')), job((3000, 'G4', 5, 'SMOKE')))
        sys.exit()
    SPL = ['G0', 'G1', 'G2', 'G3', 'G4', 'G5']
    todo = [(t, sp, s, mode) for s in (0, 1, 2) for t in (1000, 2000) for sp in SPL] + \
           [(t, sp, s, mode) for s in range(3, 10) for t in (1000, 2000) for sp in SPL]
    if len(sys.argv) > 2:
        a, b = (int(v) for v in sys.argv[2].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for res in p.imap_unordered(job, todo):
            print(*res, time.strftime('%H:%M:%S'), flush=True)
