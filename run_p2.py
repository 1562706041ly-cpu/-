"""p2: soft-weight / task-split premise test (register-p2). Frozen v1 unchanged; only input spaces change."""
import json, os, sys, io, contextlib
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/p1', '/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5',
                '/projects/sandbox/motor', '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
OUT = os.environ.get('P2_OUT', '/projects/sandbox/p2/runs')
MET = ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi', 'ari', 'kerr')
NR = 20

def job(a, smoke=False):
    ui, unit, seed = a
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M, common_ac as C
        from common_ac import v33, v34
        import run_p1 as P1
    from sklearn.metrics import adjusted_rand_score
    d = M.load(unit); D_ = d['Xs'].shape[1]; K = C.v41.K
    nm = P1.names(unit); pump = unit.startswith('100to')
    # ---- sensitivity s_j: identical to p1 (F0 pseudo-labels, high confidence) + diagnostics
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    _, _, info0 = C.method_orig(*X3, d, seed)
    pa = info0['pa']; wc = C.v41.confidence(X3[1], info0['cent'])
    s = np.zeros(D_); iqr0 = np.zeros(D_, bool); skipped = []
    for c in d['known']:
        mt = (pa == c) & (wc >= np.median(wc)); ms = d['lab'] & (d['ys'] == c)
        if mt.sum() < 5: skipped.append(int(c)); continue
        q75, q25 = np.percentile(d['Xs'][ms], [75, 25], 0); iqr = q75 - q25
        iqr0 |= ~(iqr > 0)
        diff = np.abs(np.median(d['Xa'][mt], 0) - np.median(d['Xs'][ms], 0))
        s += np.where(iqr > 0, diff / np.maximum(iqr, 1e-12), 0.0)
    s /= len(d['known'])
    order = np.argsort(s, kind='stable'); rank = np.empty(D_, int); rank[order] = np.arange(D_)
    w = 1.0 - rank / D_                                   # rank from 0 -> w in (1/D, 1]
    F1 = np.sort(order[:D_ // 2])
    perms = [np.random.default_rng([2029, ui, seed, r]).permutation(D_) for r in range(NR)]
    F3 = [np.sort(np.random.default_rng([2028, ui, seed, r]).choice(D_, D_ // 2, replace=False)) for r in range(NR)]

    def space_w(wv):
        q = np.sqrt(wv); return v33.deshift(d['Xs'] * q, d['Xa'] * q, d['Xe'] * q)
    def space_cols(cols):
        return v33.deshift(d['Xs'][:, cols], d['Xa'][:, cols], d['Xe'][:, cols])
    def ev_of(final, n_unk):
        e = C.metrics(final, d['ye'], d['known'], d['unknown'], n_unk)
        o = {m: float(e[m]) for m in MET if m in e}
        o['ari'] = float(adjusted_rand_score(d['ye'], final)); o['kerr'] = abs(int(n_unk) - 3)
        o['clu_cond'] = o['acc_unknown_clu'] / o['rec_unknown'] if o['rec_unknown'] > 0 else None
        return o
    def full(S):
        _, final, inf = C.method_orig(*S, d, seed)
        o = ev_of(final, inf['n_unk'])
        rho, _ = v34.rho_source(S[0], d, seed)
        rng = np.random.default_rng(0); cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
        o['shift'] = float(np.mean([v33.energy(cap(S[0][d['lab'] & (d['ys'] == c)]), cap(S[1][d['ya'] == c]))
                                    for c in d['known']]) / rho)
        return o, final
    # ---- F0 (decision for all W2 arms)
    o_f0, final_f0 = full(X3)
    _, _, inf = C.method_orig(*X3, d, seed)
    la, cent, ot = inf['la'], inf['cent'], inf['vmap']; known = d['known']
    pe = v33.nearest(X3[2], cent); U = [q for q in range(K) if q not in ot]
    def merge_in(S):
        sub = v34.subsamples(S[1], la, K, seed); rho, _ = v34.rho_source(S[0], d, seed)
        g, _ = v34.merge_unknown(U, sub, rho)
        final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
        assert np.array_equal(final >= 100, final_f0 >= 100) and np.array_equal(np.where(final < 100, final, -1), np.where(final_f0 < 100, final_f0, -1))
        return ev_of(final, len(set(g.values()))), final
    # smoke identity: merging in the F0 space reproduces F0 exactly
    o_chk, fin_chk = merge_in(X3); assert np.array_equal(fin_chk, final_f0), 'W2 isolation broken'
    out = dict(unit=unit, seed=seed, D=D_, var={})
    out['var']['F0'] = o_f0
    out['var']['W1'], _ = full(space_w(w))
    out['var']['W2S'], _ = merge_in(space_cols(F1))
    out['var']['W2W'], _ = merge_in(space_w(w))
    if smoke:
        return out
    for r in range(NR):
        out['var'][f'R1_{r}'], _ = full(space_w(w[perms[r]]))
        out['var'][f'R2_{r}'], _ = merge_in(space_w(w[perms[r]]))
        out['var'][f'R3_{r}'], _ = merge_in(space_cols(F3[r]))
    types = np.array([P1.ftype(n, pump) for n in nm])
    out['diag'] = dict(s=s.tolist(), w=w.tolist(), types=types.tolist(), iqr0=iqr0.tolist(), skipped_classes=skipped,
                       n_iqr0=int(iqr0.sum()), n_iqr0_in_top_half=int((iqr0 & (w > 0.5)).sum()))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{unit}_s{seed}.json', 'w'))
    return unit, seed

if __name__ == '__main__':
    import multiprocessing as mp, time
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M
    U_ = M.units()
    todo = [(i, u, s) for s in (0, 1, 2) for i, u in enumerate(U_) if not os.path.exists(f'{OUT}/{u}_s{s}.json')]
    print('todo', len(todo), flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(6) as p:
        for k, r in enumerate(p.imap_unordered(job, todo)):
            print(k + 1, r, f'{(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', len(os.listdir(OUT)), f'{(time.time() - t0) / 60:.1f} min')
