"""Direction A, development on the centrifugal pump (register_ac_motor.md section 2).
Job = (task 100to50 / 100to75, split, seed 0-2):
  v2   : run_v2(d, seed, method_orig) (= frozen method v2), its final decision fixes known / unknown for every window;
  PLz, PLcat : cnn_arms.arm_pl (frozen cnn-enc training), copied here only to also return the final representation;
               their own final eval is checked against cnn-enc/runs (same CPU, same code -> must be equal);
  A-hand / A-z / A-cat : regroup the windows v2 calls unknown in R = v2's [x~, z~_MLP] / PLz z~ / PLcat [x~, z~_CNN].
Usage: python run_a.py a:b   (job slice, 6 processes, 1 thread each; finished jobs skipped)"""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/projects/sandbox/cnn-enc')
OUT = f'{HERE}/runs_a'
TASKS = {'100to50': '50', '100to75': '75'}


def arm_pl_rep(A, v41, v40, v33, torch, d, W, seed, rep):
    """= cnn_arms.arm_pl, plus the final representation S3 (Ss, Sa, Se)."""
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res0, _, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    enc = A.new_enc(d, W, seed)
    head = v40.proj_head()
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']), torch.as_tensor(W['a'])
    pa, w, S3 = info0['pa'], w0, X3
    for rnd in range(1, v41.ROUNDS + 1):
        sel = w >= np.median(w)
        nnl = v41.nearest_label(S3[0], S3[1], d, pa)
        v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, False)
        Z3 = A.emb3(enc, W)
        S3 = v40.concat(X3, Z3) if rep == 'cat' else Z3
        res, _, info = v41.method_v1_full(*S3, d, seed)
        pa, w = info['pa'], v41.confidence(S3[1], info['cent'])
    return res['eval'], S3


def regroup(R, d, final, pa, K_u, seed, v33, v34, KMeans):
    """Register 2.1 step 3. Only the windows v2 calls unknown are touched."""
    Ua, Ue = pa >= 100, final >= 100
    out = final.copy()
    if K_u <= 1 or Ua.sum() < max(K_u, 2):
        if Ue.any():
            out[Ue] = 100
        return out, int(Ue.any() or Ua.any()), dict(K_u=K_u, rho=None)
    Ra = R[1][Ua]
    km = KMeans(n_clusters=K_u, n_init=10, random_state=seed).fit(Ra)
    sub = v34.subsamples(Ra, km.labels_, K_u, seed)
    rho, _ = v34.rho_source(R[0], d, seed)
    g, _ = v34.merge_unknown(list(range(K_u)), sub, rho)
    if Ue.any():
        q = v33.nearest(R[2][Ue], km.cluster_centers_)
        out[Ue] = 100 + np.array([g[int(v)] for v in q])
    return out, len(set(g.values())), dict(K_u=K_u, rho=rho, n_groups=len(set(g.values())))


def job(a):
    task, sp, seed = a
    import torch
    torch.set_num_threads(1)
    import common_ac as C
    import cnn_arms as A
    from common_ac import v41, v40, v33, v34, KMeans
    t0 = time.time()
    d = C.load_task(task, sp)
    dA, W = A.load(sp, TASKS[task])
    for k in ('Xs', 'Xa', 'Xe', 'ys', 'lab', 'ya', 'ye'):
        assert np.array_equal(d[k], dA[k]), k
    r = C.run_v2(d, seed, C.method_orig)
    final, pa = r['final'], r['info']['pa']
    K_u = v41.K - len(r['res']['diag']['vmap'])
    out = dict(task=task, split=sp, seed=seed, K_u=K_u)
    out['v2'] = C.metrics(final, d['ye'], d['known'], d['unknown'], r['info']['n_unk'])
    reps = dict(hand=r['S3'])
    for arm, rep in (('PLz', 'z'), ('PLcat', 'cat')):
        ev, S3 = arm_pl_rep(A, v41, v40, v33, torch, d, W, seed, rep)
        out[f'{arm}_own'] = ev
        reps[rep] = S3
    npz = {}
    for arm, key in (('A-hand', 'hand'), ('A-z', 'z'), ('A-cat', 'cat')):
        fA, n_unk, info = regroup(reps[key], d, final, pa, K_u, seed, v33, v34, KMeans)
        out[arm] = C.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        out[arm + '_info'] = info
        for m in ('acc_known', 'rec_unknown', 'H'):
            assert out[arm][m] == out['v2'][m], (arm, m)
        npz[f'final_{arm}'] = fA
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    npz.update(final_v2=final, pa_v2=pa, ye=d['ye'], ya=d['ya'])
    for key, S3 in reps.items():
        for i, part in enumerate('sae'):
            npz[f'R_{key}_{part}'] = np.asarray(S3[i], np.float32)
    np.savez_compressed(f'{OUT}/{task}_{sp}_s{seed}.npz', **npz)
    json.dump(out, open(f'{OUT}/{task}_{sp}_s{seed}.json', 'w'), default=float)
    return task, sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
    todo = [(t, sp, s) for t in TASKS for sp in SPL for s in (0, 1, 2)]
    if len(sys.argv) > 1:
        a, b = (int(v) for v in sys.argv[1].split(':')); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    print('todo', len(todo), time.strftime('%H:%M:%S'), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for res in p.imap_unordered(job, todo):
            print(*res, time.strftime('%H:%M:%S'), flush=True)
