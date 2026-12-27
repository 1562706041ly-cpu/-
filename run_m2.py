"""m2 (register_m2.md): merge-only variants of v1. v1 / M1 / M2 share k-means, energy decision (match_OT) and T_eval
assignment; only the grouping of v1's unknown clusters differs.
  v1 : energy merge at rho_s (frozen).
  M1 : centre-cosine merge on the SAME <= 300 subsamples as m1 (v34.subsamples, rng(seed)); rho_s^cos = max_c ccos of
       the 2-means halves of each known class (labelled source, random_state = seed); average linkage cut at rho_s^cos.
  M2 : mutual k-NN graph (k = min(10, n - 1), self excluded) on all T_adapt windows of v1's unknown clusters in X3;
       G_ij = 2|E_ij| / (vol_i + vol_j) (0 if denominator 0); gamma_s = min_c G(halves) on each known class's labelled
       source windows (own graph, same rule, 2-means halves random_state = seed); merge iff |E_ij| > 0 and G_ij >= gamma_s;
       connected components."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5'):
    sys.path.insert(0, p)
OUT = '/projects/sandbox/m2/runs'


def mutual_graph(X):
    from sklearn.neighbors import NearestNeighbors
    n = len(X); k = min(10, n - 1)
    nb = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    S = [set(r.tolist()) for r in nb]
    E = [(i, j) for i in range(n) for j in S[i] if i < j and i in S[j]]
    deg = np.zeros(n, int)
    for i, j in E:
        deg[i] += 1; deg[j] += 1
    return np.array(E, int).reshape(-1, 2), deg


def conn(E, deg, lab, a, b):
    ea = lab[E[:, 0]]; eb = lab[E[:, 1]]
    nE = int(np.sum(((ea == a) & (eb == b)) | ((ea == b) & (eb == a))))
    v = deg[lab == a].sum() + deg[lab == b].sum()
    return nE, (2 * nE / v if v > 0 else 0.0)


def job(a):
    unit, seed = a
    import run_m1 as M1
    import common_ac as C
    from common_ac import v33, v34, KMeans
    from sklearn.metrics import adjusted_rand_score
    t0 = time.time()
    d = M1.load(unit)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    K = 10
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in d['known']]
    sub = v34.subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    DI = M1.make_dists(seed, v33)
    E = np.array([[DI['energy'](sub[q], p) for p in P] for q in range(K)])
    ot, _ = v34.match_OT(E, True)
    Uq = sorted(q for q in range(K) if q not in ot)
    groups = {}
    groups['v1'] = M1.merge(Uq, sub, M1.rho_of(Ss, d, seed, DI['energy'], KMeans), DI['energy'])
    rho_cos = M1.rho_of(Ss, d, seed, DI['ccos'], KMeans)
    groups['M1'] = M1.merge(Uq, sub, rho_cos, DI['ccos'])
    # ---- M2
    gam = []
    srcdeg = []
    for c in d['known']:
        X = Ss[d['lab'] & (d['ys'] == c)]
        l = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_
        Eg, dg = mutual_graph(X); srcdeg.append(dg.mean())
        gam.append(conn(Eg, dg, l, 0, 1)[1])
    gamma = float(min(gam))
    ui = np.where(np.isin(la, Uq))[0]
    diag = dict(gamma_s=gamma, gamma_per_class=gam, src_mean_deg=float(np.mean(srcdeg)), n_unknown_clusters=len(Uq))
    parent = {q: q for q in Uq}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    merged_pairs, pairs_conn = [], {}
    if len(Uq) >= 2:
        Eg, dg = mutual_graph(Sa[ui]); lab = la[ui]
        diag['tgt_mean_deg'] = float(dg.mean())
        for i, qa in enumerate(Uq):
            for qb in Uq[i + 1:]:
                nE, G = conn(Eg, dg, lab, qa, qb); pairs_conn[(qa, qb)] = (nE, G)
                if nE > 0 and G >= gamma:
                    merged_pairs.append((qa, qb)); parent[find(qa)] = find(qb)
        iso = [q for q in Uq if all(pairs_conn[(min(q, r), max(q, r))][0] == 0 for r in Uq if r != q)]
        diag['isolated_share'] = len(iso) / len(Uq)
    roots = {}
    g2 = {}
    for q in Uq:
        r = find(q); roots.setdefault(r, len(roots)); g2[q] = roots[r]
    groups['M2'] = g2
    comp = {}
    for q, g in g2.items():
        comp.setdefault(g, []).append(q)
    diag['largest_component'] = max((len(v) for v in comp.values()), default=0)
    mp = set(merged_pairs)
    in_same = [(a_, b_) for v in comp.values() for i, a_ in enumerate(sorted(v)) for b_ in sorted(v)[i + 1:]]
    diag['transitive_share'] = (sum(p not in mp for p in in_same) / len(in_same)) if in_same else 0.0
    diag['n_groups_before'], diag['n_groups_after'] = len(Uq), len(comp)
    # ---- evaluate
    out = dict(unit=unit, seed=seed, var={}, M2=diag)
    ye = d['ye']; isu = ~np.isin(ye, d['known'])
    for name, g in groups.items():
        final = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
        ev = C.metrics(final, ye, d['known'], d['unknown'], len(set(g.values())))
        m = isu & (final >= 100)
        ev['ari_true'] = float(adjusted_rand_score(ye[m], final[m])) if m.sum() > 1 else float('nan')
        pa = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in la], np.int64)
        ev['groups_per_true'] = float(np.mean([sum(np.sum(pa[d['ya'] == u] == v) >= 0.1 * (d['ya'] == u).sum()
                                                  for v in set(pa[(d['ya'] == u) & (pa >= 100)].tolist())) for u in d['unknown']]))
        out['var'][name] = ev
    ref, fref, _ = C.method_orig(Ss, Sa, Se, d, seed)
    f1 = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + groups['v1'][int(q)] for q in pe])
    assert np.array_equal(fref, f1), unit
    for name in ('M1', 'M2'):
        for k in ('H', 'acc_known', 'rec_unknown'):
            assert out['var'][name][k] == out['var']['v1'][k], (unit, name, k)
    out['t'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{unit}_s{seed}.json', 'w'), default=float)
    return unit, seed, round(out['t'], 1)


if __name__ == '__main__':
    import multiprocessing as mp
    import run_m1 as M1
    todo = [(u, s) for s in (0, 1, 2) for u in M1.units() if not os.path.exists(f'{OUT}/{u}_s{s}.json')]
    print('todo', len(todo), flush=True)
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            pass
    print('done', len(os.listdir(OUT)))
