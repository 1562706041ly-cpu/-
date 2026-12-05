"""v34-cs: design v3.4 (addendum_v3_4.md, sha256 00647366...). One job = (split, seed).
Reuses v33-cs/v33.py (read-only import: input pipeline, deshift, chord energy V-statistic, energy_matrix,
OO, MO-notau, nearest, comp, evaluate). No torch, no 75 % data. See decisions_prerun.md."""
import os
import sys
import json
import time
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v33-cs')
import v33                                                     # noqa: E402
from scipy.optimize import linear_sum_assignment               # noqa: E402
from scipy.cluster.hierarchy import linkage, fcluster          # noqa: E402
from scipy.spatial.distance import squareform                  # noqa: E402
from sklearn.cluster import KMeans                             # noqa: E402
from sklearn.metrics import normalized_mutual_info_score       # noqa: E402

OUT = '/projects/sandbox/v34-cs'
SPL = v33.SPL
SEEDS = (0, 1, 2)
KS = (5, 10, 15)
NSUB = v33.NSUB
EPS = 1e-12


# ------------------------------------------------------------------ 2.1 Otsu on log e_j
def otsu_split(e):
    """Exhaustive split between sorted log e values; maximise w0*w1*(m0-m1)^2. Ties -> smallest split index.
    Returns threshold t (midpoint in log space) and boolean 'below' (e_j <= exp(t))."""
    le = np.log(np.maximum(np.asarray(e, float), EPS))
    o = np.argsort(le, kind='stable')
    s = le[o]
    n = len(s)
    best, bi = -1.0, None
    for i in range(1, n):                     # low = s[:i], high = s[i:]
        if s[i] == s[i - 1]:
            continue                          # no threshold separates equal values
        w0, w1 = i / n, (n - i) / n
        v = w0 * w1 * (s[:i].mean() - s[i:].mean()) ** 2
        if v > best + 1e-15:
            best, bi = v, i
    if bi is None:                            # all equal: every cluster below
        return float(s[-1]), np.ones(n, bool), 0.0
    t = 0.5 * (s[bi - 1] + s[bi])
    return float(t), le <= t, float(best)


def match_OT(E, keep_unknown=True):
    """Steps 1-4 of 2.1. Returns vmap (cluster -> known index) and log of fallback actions."""
    K, C = E.shape
    cstar = E.argmin(1)
    e = E[np.arange(K), cstar]
    t, below, bv = otsu_split(e)
    vmap = {q: int(cstar[q]) for q in range(K) if below[q]}
    raw = dict(vmap)
    log = []
    for c in range(C):                        # step 3
        if any(v == c for v in vmap.values()):
            continue
        cand = [q for q in range(K) if q not in vmap]
        if not cand:
            cand = [q for q in range(K) if sum(v == vmap[q] for v in vmap.values()) >= 2]
        q = min(cand, key=lambda j: (E[j, c], j))
        log.append(dict(step=3, c=c, q=int(q), E=float(E[q, c]), was_known=q in vmap))
        vmap[q] = c
    if keep_unknown and len(vmap) == K:       # step 4
        cand = [q for q in range(K) if sum(v == vmap[q] for v in vmap.values()) >= 2]
        q = max(cand, key=lambda j: (e[j], -j))
        log.append(dict(step=4, q=int(q), e=float(e[q]), was_class=int(vmap[q])))
        del vmap[q]
    return vmap, dict(t=t, exp_t=float(np.exp(t)), between_var=bv, raw_vmap={str(k): v for k, v in raw.items()},
                      n_below=int(below.sum()), log=log)


# ------------------------------------------------------------------ 3. rho_s and merging
def rho_source(Ss, d, seed):
    out = []
    for c in d['known']:
        X = Ss[d['lab'] & (d['ys'] == c)]
        lab = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_
        out.append(dict(c=int(c), n0=int((lab == 0).sum()), n1=int((lab == 1).sum()),
                        E=float(v33.energy(X[lab == 0], X[lab == 1]))))
    return float(max(o['E'] for o in out)), out


def subsamples(Sa, la, K, seed):
    """Identical draw to v33.energy_matrix: one rng(seed), clusters in index order, > 300 -> 300 w/o replacement."""
    rng = np.random.default_rng(seed)
    sub = []
    for q in range(K):
        ix = np.where(la == q)[0]
        if len(ix) > NSUB:
            ix = rng.choice(ix, NSUB, replace=False)
        sub.append(Sa[ix])
    return sub


def merge_unknown(U, sub, rho):
    """Average linkage on pairwise energy distances of unknown clusters, cut at cophenetic distance <= rho.
    Returns group dict cluster -> group id (0..g-1, ordered by smallest member cluster) and the distance matrix."""
    U = sorted(U)
    m = len(U)
    if m <= 1:
        return {q: i for i, q in enumerate(U)}, []
    D = np.zeros((m, m))
    for a in range(m):
        for b in range(a + 1, m):
            D[a, b] = D[b, a] = v33.energy(sub[U[a]], sub[U[b]])
    Z = linkage(squareform(D, checks=False), method='average')
    f = fcluster(Z, t=rho, criterion='distance')
    order = {}
    for q, g in zip(U, f):
        order.setdefault(int(g), len(order))
    return {q: order[int(g)] for q, g in zip(U, f)}, D.tolist()


# ------------------------------------------------------------------ evaluation with merged unknown categories
def evaluate_g(pred, ye, vmap, group, known, unknown):
    """= v33.evaluate, but unknown categories are groups (cluster -> group); identity grouping reproduces v33."""
    pk = np.array([known[vmap[int(q)]] if int(q) in vmap else -1 for q in pred])
    isk = np.isin(ye, known)
    acc_k = float((pk[isk] == ye[isk]).mean())
    rec_u = float((pk[~isk] == -1).mean())
    H = 0.0 if acc_k + rec_u == 0 else 2 * acc_k * rec_u / (acc_k + rec_u)
    gids = sorted(set(group.values()))
    gp = np.array([group.get(int(q), -1) for q in pred])
    yu, cu = ye[~isk], gp[~isk]
    if gids:
        M = np.array([[np.sum((cu == g) & (yu == u)) for u in unknown] for g in gids])
        r, ci = linear_sum_assignment(-M)
        acc_u = float(M[r, ci].sum() / len(yu))
        acc_u_m2o = float(M.max(1).sum() / len(yu))
    else:
        acc_u = acc_u_m2o = 0.0
    final = np.where(pk >= 0, pk, 100 + gp)
    return dict(acc_known=acc_k, rec_unknown=rec_u, H=H, acc_unknown_clu=acc_u,
                nmi=float(normalized_mutual_info_score(ye, final)),
                n_unknown_cat=len(gids), n_unknown_cat_used_eval=int(len(set(gp[gp >= 0]))),
                acc_unknown_clu_m2o_diag=acc_u_m2o)


# ------------------------------------------------------------------ diagnostics (T_adapt labels)
def cluster_decision_acc(cnt, vmap, known):
    """True decision per cluster = majority T_adapt class (known class or 'unknown'); unweighted and window-weighted."""
    cnt = np.array(cnt)
    ok, w = [], []
    for q in range(cnt.shape[0]):
        maj = int(cnt[q].argmax())
        truth = maj if maj in known else -1
        pred = known[vmap[q]] if q in vmap else -1
        ok.append(truth == pred)
        w.append(cnt[q].sum())
    ok, w = np.array(ok), np.array(w, float)
    return dict(acc=float(ok.mean()), acc_w=float((ok * w).sum() / w.sum()), n_wrong=int((~ok).sum()),
                n_known_as_unknown=int(sum(cnt[q].argmax() in known and q not in vmap for q in range(len(ok)))),
                n_unknown_as_known=int(sum(cnt[q].argmax() not in known and q in vmap for q in range(len(ok)))))


def merge_diag(cnt, group, known):
    cnt = np.array(cnt)
    groups = {}
    for q, g in group.items():
        groups.setdefault(g, []).append(q)
    rows = []
    for g, qs in sorted(groups.items()):
        majs = sorted(set(int(cnt[q].argmax()) for q in qs))
        comp_ = cnt[qs].sum(0)
        rows.append(dict(g=g, clusters=sorted(qs), maj_classes=majs, composition=comp_.tolist(),
                         purity=float(comp_.max() / max(comp_.sum(), 1))))
    multi = [r for r in rows if len(r['clusters']) >= 2]
    unk_majs = set(int(cnt[q].argmax()) for q in group if int(cnt[q].argmax()) not in known)
    return dict(groups=rows, n_groups=len(rows), n_unknown_clusters=len(group), n_merged_groups=len(multi),
                n_mixed_groups=int(sum(len(r['maj_classes']) >= 2 for r in multi)),
                n_mixed_unknown_unknown=int(sum(len([c for c in r['maj_classes'] if c not in known]) >= 2 for r in multi)),
                n_groups_with_known_maj=int(sum(any(c in known for c in r['maj_classes']) for r in rows)),
                n_true_unknown_majority_classes=len(unk_majs))


# ------------------------------------------------------------------ one K
def run_K(Ss, Sa, Se, d, K, seed, rho):
    ya, known, unknown = d['ya'], d['known'], d['unknown']
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = v33.energy_matrix(Sa, la, K, P, seed)
    sub = subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    cnt = v33.comp(la, ya, K)
    ot, otinfo = match_OT(E, True)
    otn, otninfo = match_OT(E, False)
    res = dict(K=K, purity=float(sum(max(r) for r in cnt) / len(ya)), sizes=np.bincount(la, minlength=K).tolist(),
               composition=cnt, E=E.tolist(), cstar=E.argmin(1).tolist(), e=E.min(1).tolist(),
               OT_info=otinfo, OTnoMin_info=otninfo, eval_cluster_counts=np.bincount(pe, minlength=K).tolist())
    ident = lambda vm: {q: i for i, q in enumerate(q for q in range(K) if q not in vm)}
    arms = {}
    for tag, vm in (('OT', ot), ('OTnoMin', otn)):
        g, D = merge_unknown([q for q in range(K) if q not in vm], sub, rho)
        arms[tag] = (vm, g, D)
    arms['OTnoMerge'] = (ot, ident(ot), None)
    arms['MOnotau'] = (v33.match_MOnotau(E), None, None)
    arms['OO'] = (v33.match_OO(E), None, None)
    for tag, (vm, g, D) in arms.items():
        if g is None:
            g = ident(vm)
        ev = evaluate_g(pe, d['ye'], vm, g, known, unknown)
        if tag in ('OO', 'MOnotau', 'OTnoMerge'):          # identity grouping must equal v33.evaluate exactly
            ref = v33.evaluate(pe, d['ye'], vm, K, known, unknown)
            assert all(abs(ev[k] - ref[k]) < 1e-12 for k in ref), (tag, ev, ref)
        res[tag] = dict(vmap={str(q): v for q, v in vm.items()}, group={str(q): v for q, v in g.items()},
                        eval=ev, cdec=cluster_decision_acc(cnt, vm, known), merge=merge_diag(cnt, g, known),
                        D_unknown=D)
    rawvm = {int(q): v for q, v in otinfo['raw_vmap'].items()}
    res['OT_raw_otsu_cdec'] = cluster_decision_acc(cnt, rawvm, known)
    return res


def job(args):
    sp, seed = args
    t0 = time.time()
    d = v33.load(sp)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    rho, rho_detail = rho_source(Ss, d, seed)
    out = dict(split=sp, seed=seed, rho_s=rho, rho_detail=rho_detail, n=dict(adapt=len(Sa), eval=len(Se)))
    for K in KS:
        t1 = time.time()
        out[f'K{K}'] = run_K(Ss, Sa, Se, d, K, seed, rho)
        out[f'K{K}']['t'] = time.time() - t1
    out['t_total'] = time.time() - t0
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'))
    return sp, seed, out['t_total']


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in SPL for s in SEEDS]
    t0 = time.time()
    with mp.get_context('fork').Pool(8) as pool:
        for sp, s, t in pool.imap_unordered(job, todo):
            print(f'{sp} seed {s} done in {t:.1f}s (wall {time.time() - t0:.1f}s)', flush=True)
    print('all done wall', round(time.time() - t0, 1), 's', flush=True)
