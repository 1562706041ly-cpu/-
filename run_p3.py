"""p3 (register-p3). A: order spectrum / envelope order spectrum as merge spaces (W2 isolation) + cross-view
neighbour diagnostics. B: reliability of hand-feature cross-group relations. Frozen v1 decision (F0) everywhere."""
import json, os, sys, io, contextlib
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor',
                '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
OUT = os.environ.get('P3_OUT', '/projects/sandbox/p3/runs')
POOL = {'100to': ('/projects/sandbox/ab-gpu/data/ab_pump.npz', None),
        '2000to': ('/projects/sandbox/ab-gpu/data/ab_motor.npz', '/projects/sandbox/p3/views/env_motor.npz'),
        'g3000': ('/projects/sandbox/r1/data/ab_gearm.npz', '/projects/sandbox/p3/views/env_gearm.npz'),
        'h40': ('/projects/sandbox/r1/data/ab_hust.npz', '/projects/sandbox/p3/views/env_hust.npz')}
ISO4K = (4000 / np.sqrt(2), 4000 * np.sqrt(2))
RATED_RPM = 1475.0
_C = {}

def pool(unit):
    k = next(p for p in POOL if unit.startswith(p))
    if k not in _C:
        z = np.load(POOL[k][0]); e = np.load(POOL[k][1]) if POOL[k][1] else None
        _C[k] = (z, z['W'], None if e is None else e['E'], None if e is None else e['mapped'])
    return k, _C[k]

def amp(x):            # (n, C, N) -> log1p Hann amplitude spectrum (n, C, N//2+1)
    x = np.asarray(x, np.float64); x = x - x.mean(-1, keepdims=True); w = np.hanning(x.shape[-1])
    return np.log1p(2 * np.abs(np.fft.rfft(x * w, axis=-1)) / w.sum())

def pump_env(x, fs):   # = feat-cs-v1 envelope definition: FFT band selection (ISO 4 kHz octave), squared envelope
    x = np.asarray(x, np.float64); x = x - x.mean(-1, keepdims=True); N = x.shape[-1]; df = fs / N
    Xr = np.fft.rfft(x, axis=-1); i0, i1 = int(np.ceil(ISO4K[0] / df)), int(np.floor(ISO4K[1] / df))
    Z = np.zeros(x.shape, complex); Z[..., i0:i1 + 1] = 2 * Xr[..., i0:i1 + 1]
    return np.abs(np.fft.ifft(Z, axis=-1)) ** 2

def to_grid(A, fr, fs, N, grid):  # frequency axis -> order axis, linear interpolation per channel
    o = np.fft.rfftfreq(N, 1 / fs) / fr
    return np.stack([np.stack([np.interp(grid, o, a[c]) for c in range(a.shape[0])]) for a in A])

def time_grid(unit):
    if unit.startswith('100to'):
        fs = 20000.0; fs_, ft_ = RATED_RPM / 60, RATED_RPM / 60 * int(unit[5:7]) / 100
    else:
        fs = 25600.0; fs_, ft_ = 40.0, float(unit.split('_')[0][5:])
    N = 2048; df = fs / N
    step = max(df / fs_, df / ft_); omax = min(fs / 2 / fs_, fs / 2 / ft_)
    return fs, fs_, ft_, np.arange(0, omax + 1e-9, step)

def views(unit, d):
    k, (z, W, E, mapped) = pool(unit)
    idx = {p: z[f'{unit}|{p}'] for p in 'sae'}
    out = {}
    if k in ('100to', 'h40'):
        fs, fr_s, fr_t, grid = time_grid(unit)
        for p in 'sae':
            x = W[idx[p]].astype(np.float64); fr = fr_s if p == 's' else fr_t
            e = pump_env(x, fs) if k == '100to' else E[idx[p]].astype(np.float64)
            out[p] = (to_grid(amp(x), fr, fs, 2048, grid).reshape(len(x), -1), to_grid(amp(e), fr, fs, 2048, grid).reshape(len(x), -1))
    else:                                     # angle domain: native order bins (128 samples / rev, 16 rev)
        for p in 'sae':
            assert mapped[idx[p]].all()
            out[p] = (amp(W[idx[p]]).reshape(len(idx[p]), -1), amp(E[idx[p]]).reshape(len(idx[p]), -1))
    return out

def knn(S, k):
    G = S @ S.T; np.fill_diagonal(G, -np.inf)
    return np.argsort(-G, axis=1, kind='stable')[:, :k]

def vote(nb, y):
    out = np.empty(len(nb), y.dtype)
    for i, row in enumerate(nb):
        lab, cnt = np.unique(y[row], return_counts=True); best = lab[cnt == cnt.max()]
        out[i] = next(y[j] for j in row if y[j] in best)          # tie -> nearest neighbour among tied labels
    return out

def diag_views(Sh, So, Se_, y, g, isu, k=10):
    n = len(y)
    if n < k + 1: return None
    N = {'hand': knn(Sh, k), 'OS': knn(So, k), 'EOS': knn(Se_, k)}
    o = {}
    for v, nb in list(N.items()):
        same = (y[nb] == y[:, None])
        o[f'pur_{v}'] = float(same.mean()); o[f'pur_{v}_unk'] = float(same[isu].mean()) if isu.any() else None
        pr = vote(nb, y); o[f'acc_{v}'] = float((pr == y).mean())
        N[v + '_ok'] = pr == y
    a, b = N['OS'], N['EOS']
    J = [np.intersect1d(a[i], b[i]) for i in range(n)]
    o['jaccard'] = float(np.mean([len(J[i]) / len(np.union1d(a[i], b[i])) for i in range(n)]))
    o['joint_cov'] = float(np.mean([len(j) > 0 for j in J]))
    pairs = [(i, j) for i in range(n) for j in J[i]]
    o['joint_pur'] = float(np.mean([y[i] == y[j] for i, j in pairs])) if pairs else None
    cp = [(i, j) for i, j in pairs if g[i] != g[j]]
    o['joint_cross_frac'] = len(cp) / len(pairs) if pairs else None
    o['joint_cross_pur'] = float(np.mean([y[i] == y[j] for i, j in cp])) if cp else None
    iu = np.triu_indices(n, 1); cg = g[iu[0]] != g[iu[1]]
    o['cross_base'] = float((y[iu[0]][cg] == y[iu[1]][cg]).mean()) if cg.any() else None
    oko, oke = N['OS_ok'], N['EOS_ok']
    o['os_wrong_eos_right'] = float((~oko & oke).mean()); o['eos_wrong_os_right'] = float((oko & ~oke).mean())
    o['both_right'] = float((oko & oke).mean()); o['both_wrong'] = float((~oko & ~oke).mean())
    return o

def auroc(s, t):
    from scipy.stats import rankdata
    t = np.asarray(t, bool); n1, n0 = t.sum(), (~t).sum()
    if n1 == 0 or n0 == 0: return None
    r = rankdata(s); return float((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def part_b(S, y, g, rng, k, m=3):
    n = len(y)
    if n < k + 1: return None
    nb = knn(S, k); A = np.zeros((n, n), bool); A[np.repeat(np.arange(n), k), nb.ravel()] = True
    Mu = A & A.T; I, J = np.where(np.triu(Mu, 1))
    cross = g[I] != g[J]
    o = dict(n=int(n), n_edges=int(len(I)), n_cross=int(cross.sum()))
    o['P_within'] = float((y[I][~cross] == y[J][~cross]).mean()) if (~cross).any() else None
    o['P_cross'] = float((y[I][cross] == y[J][cross]).mean()) if cross.any() else None
    iu = np.triu_indices(n, 1); cg = g[iu[0]] != g[iu[1]]
    o['B_cross'] = float((y[iu[0]][cg] == y[iu[1]][cg]).mean()) if cg.any() else None
    o['dP'] = None if o['P_cross'] is None or o['B_cross'] is None else o['P_cross'] - o['B_cross']
    o['lift'] = None if o['dP'] is None or o['B_cross'] == 0 else o['P_cross'] / o['B_cross']
    # groups: mode label, purity, ties undeterminable
    G = sorted(set(g.tolist())); mode, pur = {}, {}
    for q in G:
        lab, cnt = np.unique(y[g == q], return_counts=True)
        mode[q] = None if (cnt == cnt.max()).sum() > 1 else lab[cnt.argmax()]; pur[q] = cnt.max() / cnt.sum()
    o['n_groups'] = len(G); o['n_groups_tie'] = sum(v is None for v in mode.values())
    o['group_purity_mean'] = float(np.mean(list(pur.values())))
    E = {}
    for a_, b_ in zip(g[I][cross], g[J][cross]):
        key = (min(a_, b_), max(a_, b_)); E[key] = E.get(key, 0) + 1
    for tag, ok in (('', lambda q: True), ('_pur08', lambda q: pur[q] >= 0.8)):
        same_p, diff_p = [], []
        for x in range(len(G)):
            for z_ in range(x + 1, len(G)):
                p, q = G[x], G[z_]
                if mode[p] is None or mode[q] is None or not (ok(p) and ok(q)): continue
                (same_p if mode[p] == mode[q] else diff_p).append(E.get((p, q), 0) >= m)
        o['n_oversplit_pairs' + tag] = len(same_p); o['n_diff_pairs' + tag] = len(diff_p)
        o['cover' + tag] = float(np.mean(same_p)) if same_p else None
        o['falselink' + tag] = float(np.mean(diff_p)) if diff_p else None
    ci = np.where(cg)[0]
    if len(ci) > 200000: ci = rng.choice(ci, 200000, replace=False)
    a_, b_ = iu[0][ci], iu[1][ci]
    o['auroc'] = auroc(np.sum(S[a_] * S[b_], 1), y[a_] == y[b_]) if len(ci) else None
    return o

def job(a, smoke=False):
    ui, unit, seed = a
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M, common_ac as C
        from common_ac import v33, v34
    from sklearn.metrics import adjusted_rand_score
    d = M.load(unit); K = C.v41.K; known = d['known']
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    _, final_f0, inf = C.method_orig(*X3, d, seed)
    la, cent, ot, pa = inf['la'], inf['cent'], inf['vmap'], inf['pa']
    pe = v33.nearest(X3[2], cent); U = [q for q in range(K) if q not in ot]
    def ev_of(final, n_unk):
        e = C.metrics(final, d['ye'], known, d['unknown'], n_unk)
        o = {m: float(e[m]) for m in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi')}
        o['ari'] = float(adjusted_rand_score(d['ye'], final)); o['kerr'] = abs(int(n_unk) - 3)
        o['clu_cond'] = o['acc_unknown_clu'] / o['rec_unknown'] if o['rec_unknown'] > 0 else None
        return o
    def merge_in(S):
        sub = v34.subsamples(S[1], la, K, seed); rho, _ = v34.rho_source(S[0], d, seed)
        g, _ = v34.merge_unknown(U, sub, rho)
        final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
        assert np.array_equal(np.where(final < 100, final, -1), np.where(final_f0 < 100, final_f0, -1))
        return ev_of(final, len(set(g.values()))), final
    o0, fchk = merge_in(X3); assert np.array_equal(fchk, final_f0), 'isolation'
    out = dict(unit=unit, seed=seed, A=None, B={}, F0=o0)
    rej = pa >= 100; ya = d['ya']; g = pa[rej] - 100; y = ya[rej]; isu = ~np.isin(y, known)
    rng = np.random.default_rng([3031, ui, seed])
    for k in (10, 5, 20):
        out['B'][f'k{k}'] = part_b(X3[1][rej], y, g, rng, k)
    if not unit.startswith('mcc5H'):
        V = views(unit, d)
        OS = v33.deshift(V['s'][0], V['a'][0], V['e'][0]); ES = v33.deshift(V['s'][1], V['a'][1], V['e'][1])
        OE = tuple(np.hstack([o_, e_]) / np.sqrt(2) for o_, e_ in zip(OS, ES))
        HOE = tuple(np.hstack([h_, o_, e_]) / np.sqrt(3) for h_, o_, e_ in zip(X3, OS, ES))
        A = dict(dims=[int(OS[0].shape[1]), int(ES[0].shape[1])])
        for nm, S in (('OS', OS), ('EOS', ES), ('OE', OE), ('HOE', HOE)):
            A[nm], _ = merge_in(S)
        A['diag'] = diag_views(X3[1][rej], OS[1][rej], ES[1][rej], y, g, isu)
        A['diag_unk_only'] = diag_views(X3[1][rej][isu], OS[1][rej][isu], ES[1][rej][isu], y[isu], g[isu], np.ones(isu.sum(), bool))
        out['A'] = A
    if smoke: return out
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{unit}_s{seed}.json', 'w'), default=float)
    return unit, seed

if __name__ == '__main__':
    import multiprocessing as mp, time
    with contextlib.redirect_stdout(io.StringIO()):
        import run_m1 as M
    U_ = M.units()
    todo = [(i, u, s) for s in (0, 1, 2) for i, u in enumerate(U_) if not os.path.exists(f'{OUT}/{u}_s{s}.json')]
    todo.sort(key=lambda a: a[1])                     # group by dataset so each worker reuses its cached pool
    print('todo', len(todo), flush=True); t0 = time.time()
    with mp.get_context('spawn').Pool(6, maxtasksperchild=12) as p:
        for k, r in enumerate(p.imap_unordered(job, todo, chunksize=3)):
            print(k + 1, r, f'{(time.time() - t0) / 60:.1f} min', flush=True)
    print('done', len(os.listdir(OUT)), f'{(time.time() - t0) / 60:.1f} min')
