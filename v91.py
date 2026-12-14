"""v9.1 (design-v3/addendum_v9_1.md): within-cluster split check + relabel as unknown (SR). Arms RL-T, RL-D, RL-D0."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import v41                                                     # noqa: E402
from v41 import v40, v33, v34, EV, torch                       # noqa: E402
from sklearn.cluster import KMeans                             # noqa: E402


def sr(S3, d, res, info, seed):
    """Returns relabelled T_adapt labels pa2, T_eval labels pe2, n_unknown_cat, stats."""
    Ss, Sa, Se = S3
    known = d['known']
    pa, la, cent = info['pa'], info['la'], info['cent']
    t, _, _ = v34.otsu_split(np.asarray(res['diag']['e'], float))
    rho, _ = v34.rho_source(Ss, d, seed)
    rng = np.random.default_rng(seed)
    P = {c: Ss[d['lab'] & (d['ys'] == c)] for c in known}
    units = []                     # (rows, label or None for unknown, center)
    halves = {}                    # cluster q -> (half centers, [unit index of half 0, half 1])
    for q in range(len(cent)):
        rows = np.where(la == q)[0]
        if len(rows) == 0:
            continue
        c = int(pa[rows[0]])
        if c >= 100 or len(rows) < 4:
            units.append([rows, None if c >= 100 else c, cent[q]]); continue
        km = KMeans(2, n_init=10, random_state=seed).fit(Sa[rows])
        hu = []
        for h in (0, 1):
            hr = rows[km.labels_ == h]
            sub = hr if len(hr) <= v34.NSUB else rng.choice(hr, v34.NSUB, replace=False)
            E = v33.energy(Sa[sub], P[c])
            units.append([hr, c, km.cluster_centers_[h], np.log(max(E, v34.EPS)) > t, E])
            hu.append(len(units) - 1)
        halves[q] = (km.cluster_centers_, hu)
    for c in known:                # guard: keep at least one known unit per class
        cu = [i for i, u in enumerate(units) if u[1] == c]
        if cu and all(len(units[i]) > 3 and units[i][3] for i in cu):
            units[min(cu, key=lambda i: units[i][4])][3] = False
    for u in units:
        if len(u) > 3 and u[3]:
            u[1] = None
    unk = [i for i, u in enumerate(units) if u[1] is None]
    sub = []
    for i in range(len(units)):
        r = units[i][0]
        sub.append(Sa[r if len(r) <= v34.NSUB else rng.choice(r, v34.NSUB, replace=False)])
    g, _ = v34.merge_unknown(unk, sub, rho)
    lab = {i: (units[i][1] if units[i][1] is not None else 100 + g[i]) for i in range(len(units))}
    pa2 = np.empty(len(pa), np.int64)
    for i, u in enumerate(units):
        pa2[u[0]] = lab[i]
    unit_of_cluster = {}
    for i, u in enumerate(units):
        if len(u) <= 3:
            unit_of_cluster[int(la[u[0][0]])] = i
    qe = v33.nearest(Se, cent)
    pe2 = np.empty(len(Se), np.int64)
    for j, q in enumerate(qe):
        q = int(q)
        if q in halves:
            hc, hu = halves[q]
            pe2[j] = lab[hu[int(np.argmin(((hc - Se[j]) ** 2).sum(1)))]]
        else:
            pe2[j] = lab[unit_of_cluster[q]]
    changed = (pa2 >= 100) & (pa < 100)
    return pa2, pe2, len(set(g.values())), changed


def run_job(sp, seed):
    d = v33.load(sp)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    ev = lambda f, n: EV.evaluate_final(f, d['ye'], d['known'], d['unknown'], n)
    isk = np.isin(d['ya'], d['known'])
    out = dict(split=sp, seed=seed)
    res0, final0, info0 = v41.method_v1_full(*X3, d, seed)
    out['round0'] = res0['eval']
    pa20, pe20, n0, ch0 = sr(X3, d, res0, info0, seed)
    out['RL-D0'] = dict(final_eval=ev(pe20, n0), changed_frac=float(ch0.mean()), changed_true_unknown=float((~isk[ch0]).mean()) if ch0.any() else float('nan'))
    w0 = v41.confidence(X3[1], info0['cent'])
    Xs_t, Xa_t = (torch.as_tensor(np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa']))
    torch.manual_seed(seed)
    enc, head = v40.MLP(d['Xs'].shape[1]), v40.proj_head()
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    res, info, w, S3 = res0, info0, w0, X3
    rounds = []
    for rnd in range(1, v41.ROUNDS + 1):
        pa2, pe2, nn, ch = sr(S3, d, res, info, seed)
        sel = w >= np.median(w)
        nnl = v41.nearest_label(S3[0], S3[1], d, pa2)
        v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa2, w, sel, nnl, False)
        Z = [v40.embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
        S3 = v40.concat(X3, v40.ztilde(*Z))
        res, final, info = v41.method_v1_full(*S3, d, seed)
        rounds.append(dict(eval=res['eval'], changed_frac=float(ch.mean()),
                           changed_true_unknown=float((~isk[ch]).mean()) if ch.any() else float('nan'),
                           pl_sr=v41.pl_metrics(pa2, d['ya'], d['known'], d['unknown'])))
        w = v41.confidence(S3[1], info['cent'])
    pa3, pe3, n3, ch3 = sr(S3, d, res, info, seed)
    out['RL-T'] = dict(final_eval=rounds[-1]['eval'], rounds=rounds)
    out['RL-D'] = dict(final_eval=ev(pe3, n3), changed_frac=float(ch3.mean()))
    return out


def job(a):
    sp, seed = a
    torch.set_num_threads(1)
    t0 = time.time()
    out = run_job(sp, seed)
    out['t'] = time.time() - t0
    os.makedirs('/projects/sandbox/v91/runs', exist_ok=True)
    json.dump(out, open(f'/projects/sandbox/v91/runs/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, round(out['t'])


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in EV.SPL for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'/projects/sandbox/v91/runs/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            print(*r, flush=True)
