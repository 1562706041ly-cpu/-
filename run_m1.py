"""m1 (register_m1.md): distance ablation of v1 (A / B) and rho_s transfer test (C). Sandbox CPU."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/ac-dev', '/projects/sandbox/mcc5'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/m1/runs'
PK = {'100to': 'ab-gpu/data/ab_pump.npz', '2000to': 'ab-gpu/data/ab_motor.npz', 'g3000to': 'r1/data/ab_gearm.npz',
      'h40to': 'r1/data/ab_hust.npz'}
_Z = {}


def load(unit):
    if unit.startswith('mcc5H_'):
        import data_mcc5 as DM
        return DM.load(unit.split('_')[1], 1000)
    p = next(k for k in PK if unit.startswith(k))
    if p not in _Z:
        _Z[p] = np.load('/projects/sandbox/' + PK[p])
    Z = _Z[p]; g = lambda k: Z[f'{unit}|{k}']
    P = Z['F']; Xs, Xa, Xe = P[g('s')], P[g('a')], P[g('e')]
    ms, ss = Xs.mean(0), Xs.std(0); ss[ss == 0] = 1
    ma, sa = Xa.mean(0), Xa.std(0); sa[sa == 0] = 1
    return dict(Xs=(Xs - ms) / ss, Xa=(Xa - ma) / sa, Xe=(Xe - ma) / sa, ys=g('ys'), lab=g('lab'), ya=g('ya'), ye=g('ye'),
                known=[0, 1], unknown=[2, 3, 4])


# ------------------------------------------------------------------ distances
def make_dists(seed, v33):
    dirs = {}

    def energy(P, Q):
        return v33.energy(P, Q)

    def mmd(P, Q):
        from scipy.spatial.distance import cdist
        U = np.concatenate([P, Q]); D = cdist(U, U)
        s2 = np.median(D[np.triu_indices(len(U), 1)]) ** 2 + 1e-12
        K = np.exp(-D ** 2 / (2 * s2)); n = len(P)
        return float(max(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean(), 0.0))

    def ccos(P, Q):
        a, b = P.mean(0), Q.mean(0)
        return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def sw1(P, Q):
        D = P.shape[1]
        if D not in dirs:
            v = np.random.default_rng([seed, 2027]).standard_normal((50, D)); dirs[D] = v / np.linalg.norm(v, axis=1, keepdims=True)
        qs = np.linspace(0.005, 0.995, 100)
        a, b = P @ dirs[D].T, Q @ dirs[D].T
        return float(np.mean(np.abs(np.quantile(a, qs, axis=0) - np.quantile(b, qs, axis=0))))
    return dict(energy=energy, mmd=mmd, ccos=ccos, sw1=sw1)


def rho_of(Ss, d, seed, dist, KMeans):
    out = []
    for c in d['known']:
        X = Ss[d['lab'] & (d['ys'] == c)]
        l = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_
        out.append(dist(X[l == 0], X[l == 1]))
    return float(max(out))


def merge(U, sub, rho, dist):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    U = sorted(U); m = len(U)
    if m <= 1:
        return {q: i for i, q in enumerate(U)}
    D = np.zeros((m, m))
    for a in range(m):
        for b in range(a + 1, m):
            D[a, b] = D[b, a] = dist(sub[U[a]], sub[U[b]])
    f = fcluster(linkage(squareform(D, checks=False), method='average'), t=rho, criterion='distance')
    order = {}
    for g in f:
        order.setdefault(int(g), len(order))
    return {q: order[int(g)] for q, g in zip(U, f)}


def job(a):
    unit, seed = a
    import common_ac as C
    from common_ac import v33, v34, KMeans
    t0 = time.time()
    d = load(unit)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    K = 10
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in d['known']]
    sub = v34.subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    DI = make_dists(seed, v33)
    rho_e = rho_of(Ss, d, seed, DI['energy'], KMeans)
    out = dict(unit=unit, seed=seed, var={})
    for name, dist in DI.items():
        E = np.array([[dist(sub[q], p) for p in P] for q in range(K)])
        ot, _ = v34.match_OT(E, True)
        Uq = [q for q in range(K) if q not in ot]
        for exp in ('A', 'B'):
            if exp == 'B' and name == 'energy':
                continue
            md, rho = (DI['energy'], rho_e) if exp == 'A' else (dist, rho_of(Ss, d, seed, dist, KMeans))
            g = merge(Uq, sub, rho, md)
            final = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
            pa = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in la], np.int64)
            n_unk = len(set(g.values()))
            out['var'][f'{exp}_{name}'] = C.metrics(final, d['ye'], d['known'], d['unknown'], n_unk)
            if exp == 'A' and name == 'energy':
                ref, fref, _ = C.method_orig(Ss, Sa, Se, d, seed)
                assert np.array_equal(fref, final), unit
                pa_e = pa
    # ---- C: rho_s transfer
    rng = np.random.default_rng(0)
    cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
    ya = d['ya']; Rc, spread, Rk = {}, {}, {}
    for u in d['unknown']:
        X = Sa[ya == u]
        l = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_
        Rc[u] = v33.energy(X[l == 0], X[l == 1]) / rho_e
        grp = pa_e[ya == u]; grp = grp[grp >= 100]
        spread[u] = int(sum(np.sum(grp == v) >= 0.1 * (ya == u).sum() for v in set(grp.tolist())))
    for k in d['known']:
        X = Sa[ya == k]
        l = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_
        Rk[k] = v33.energy(X[l == 0], X[l == 1]) / rho_e
    T = {u: cap(Sa[ya == u]) for u in d['unknown']}
    Rint = min(v33.energy(T[i], T[j]) for i in d['unknown'] for j in d['unknown'] if i < j) / rho_e
    out['C'] = dict(rho_s=rho_e, R_c={str(k): v for k, v in Rc.items()}, R_known={str(k): v for k, v in Rk.items()}, R_inter=Rint,
                    spread={str(k): v for k, v in spread.items()}, K_hat=out['var']['A_energy']['n_unknown_cat'])
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{unit}_s{seed}.json', 'w'), default=float)
    return unit, seed, round(out['t'])


def units():
    S = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
    return [f'{t}_{s}' for t in ('100to50', '100to75') for s in S] + [f'2000to{t}_R{i}' for t in (1000, 3000) for i in range(6)] + \
        [f'g3000to{t}_G{i}' for t in (1000, 2000) for i in range(6)] + [f'h40to{t}_T{i}' for t in (20, 70) for i in range(6)] + \
        [f'mcc5H_M{i}' for i in range(6)]


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(u, s) for s in (0, 1, 2) for u in units() if not os.path.exists(f'{OUT}/{u}_s{s}.json')]
    if len(sys.argv) > 1:
        a, b = map(int, sys.argv[1].split(':')); todo = todo[a:b]
    print('todo', len(todo), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
