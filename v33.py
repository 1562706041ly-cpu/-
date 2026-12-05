"""v33-cs: design v3.3 (addendum_v3_3.md, sha256 357b15f3...). One job = (split, seed).
Reads only feat-cs-v1 features and data-cs-v1 splits (read-only). No torch, no 75 % data.
Input pipeline copied verbatim from enc-cs-v1 enc.load_split (enc.py imports torch, so it is not imported).
See decisions_prerun.md for every implementation choice."""
import os
import sys
import json
import time
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

OUT = '/projects/sandbox/v33-cs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
KS = (5, 10, 15)
NSUB = 300
TAU_FACTOR = 1.5


# ------------------------------------------------------------------ input (= v3.2 section 1)
def load(sp):
    import baseline as BL                      # feat-cs-v1 (LOGSET, kept, F_all); loads features at import
    from common import SPLITS, assert_allowed
    s = np.load(assert_allowed(f'{SPLITS}/cs_{sp}.npz'))
    ms, mt = s['meta_src'], s['meta_tgt']
    si, ti = ms['pool_index'], mt['pool_index']
    assert np.all(BL.z['record_key'][si] == ms['record']) and np.all(BL.z['record_key'][ti] == mt['record'])
    assert np.all(BL.DOMAIN[si] == '100') and np.all(BL.DOMAIN[ti] == '50')
    part = s['part_tgt']
    feat = BL.kept
    assert len(feat) == 222
    cols = [BL.names.index(n) for n in feat]
    X = BL.F_all[:, cols].copy()
    for j, n in enumerate(feat):
        if n in BL.LOGSET:
            X[:, j] = np.log(X[:, j])
    Xs, Xa, Xe = X[si], X[ti[part == 0]], X[ti[part == 1]]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    d = dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_,
             ys=s['y_src'], lab=s['lab_src'], ya=s['y_tgt'][part == 0], ye=s['y_tgt'][part == 1],
             inst_s=ms['installation'],
             known=[int(k) for k in s['known_labels']], unknown=[int(k) for k in s['unknown_labels']])
    assert d['known'] == [0, 1]
    return d


def norm(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def deshift(Xs, Xa, Xe):
    mu_s, mu_t = Xs.mean(0), Xa.mean(0)
    return norm(Xs - mu_s), norm(Xa - mu_t), norm(Xe - mu_t)


# ------------------------------------------------------------------ energy distance (chord, section 3)
def chord(A, B):
    """||a - b|| computed directly (scipy cdist); on unit vectors equals sqrt(2 - 2cos) but without the ~1e-6
    rounding error of sqrt(2 - 2cos) at cos ~ 1 (self-distances)."""
    return cdist(A, B)


def energy(P, Q, ustat=False):
    """V-statistic (registered, = v3.2 M1-chord). ustat=True: U-statistic (diagonal excluded), diagnostic only."""
    if not ustat:
        return 2 * chord(P, Q).mean() - chord(P, P).mean() - chord(Q, Q).mean()
    n, m = len(P), len(Q)
    return 2 * chord(P, Q).mean() - chord(P, P).sum() / (n * (n - 1)) - chord(Q, Q).sum() / (m * (m - 1))


def tau_source(Ss, d):
    """Leave-one-installation-out within each known class, on labelled source windows."""
    out = []
    for c in d['known']:
        mc = d['lab'] & (d['ys'] == c)
        for inst in sorted(set(d['inst_s'][mc])):
            P = Ss[mc & (d['inst_s'] == inst)]
            Q = Ss[mc & (d['inst_s'] != inst)]
            out.append(dict(c=int(c), inst=str(inst), n_p=int(len(P)), n_q=int(len(Q)),
                            E=float(energy(P, Q)), E_u=float(energy(P, Q, True))))
    return float(max(o['E'] for o in out)), out


def energy_matrix(Sa, la, K, P, seed):
    """E[j, c]; target cluster subsampled to <= 300 windows, one rng per (run, K), clusters in index order."""
    rng = np.random.default_rng(seed)
    E, Eu = np.zeros((K, len(P))), np.zeros((K, len(P)))
    for q in range(K):
        ix = np.where(la == q)[0]
        if len(ix) > NSUB:
            ix = rng.choice(ix, NSUB, replace=False)
        X = Sa[ix]
        for c, p in enumerate(P):
            E[q, c] = energy(X, p)
            Eu[q, c] = energy(X, p, True) if len(X) > 1 else np.nan
    return E, Eu


# ------------------------------------------------------------------ matching (section 4); vmap: cluster -> known index
def match_OO(E):
    r, c = linear_sum_assignment(E)
    return {int(a): int(b) for a, b in zip(r, c)}


def match_MO(E, tau):
    K, C = E.shape
    cstar = E.argmin(1)
    e = E[np.arange(K), cstar]
    vmap = {q: int(cstar[q]) for q in range(K) if e[q] <= tau}
    fallback = []
    for c in range(C):
        if any(v == c for v in vmap.values()):
            continue
        cand = [q for q in range(K) if q not in vmap]
        if not cand:            # all clusters known: take from a class that keeps >= 1 cluster
            cand = [q for q in range(K) if sum(v == vmap[q] for v in vmap.values()) >= 2]
        q = min(cand, key=lambda j: (E[j, c], j))
        fallback.append(dict(c=c, q=int(q), E=float(E[q, c]), was_known=q in vmap))
        vmap[q] = c
    return vmap, fallback


def match_MOnotau(E):
    K = E.shape[0]
    cstar = E.argmin(1)
    e = E[np.arange(K), cstar]
    keep = np.argsort(e, kind='stable')[:2]
    return {int(q): int(cstar[q]) for q in keep}


def match_D_MO(la, ya, K, known):
    vm = {}
    for q in range(K):
        m = la == q
        if not m.any():
            continue
        maj = int(np.bincount(ya[m], minlength=5).argmax())
        if maj in known:
            vm[q] = known.index(maj)
    return vm


def match_D_OO(la, ya, K, known):
    M = np.array([[np.sum((la == q) & (ya == k)) for k in known] for q in range(K)])
    r, c = linear_sum_assignment(-M)
    return {int(a): int(b) for a, b in zip(r, c)}


# ------------------------------------------------------------------ inference / evaluation (sections 5, 6)
def nearest(S, cent):
    return ((S[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)


def evaluate(pred, ye, vmap, K, known, unknown):
    """Same formulas as feat-cs-v1 baseline.evaluate / enc.evaluate_idx. Known clusters of the same class form
    one output category (relevant for NMI only); every unknown cluster is its own category; unknown categories
    beyond the 3 Hungarian matches count as errors (rectangular Hungarian)."""
    pk = np.array([known[vmap[int(q)]] if int(q) in vmap else -1 for q in pred])
    isk = np.isin(ye, known)
    acc_k = float((pk[isk] == ye[isk]).mean())
    rec_u = float((pk[~isk] == -1).mean())
    H = 0.0 if acc_k + rec_u == 0 else 2 * acc_k * rec_u / (acc_k + rec_u)
    uc = [q for q in range(K) if q not in vmap]
    yu, cu = ye[~isk], pred[~isk]
    if uc:
        M = np.array([[np.sum((cu == q) & (yu == u)) for u in unknown] for q in uc])
        r, ci = linear_sum_assignment(-M)
        acc_u = float(M[r, ci].sum() / len(yu))
        # diagnostic only: each unknown category -> its majority unknown class (many-to-one, no extra-category penalty)
        acc_u_m2o = float(M.max(1).sum() / len(yu))
    else:
        acc_u = acc_u_m2o = 0.0
    final = np.where(pk >= 0, pk, 100 + pred)
    return dict(acc_known=acc_k, rec_unknown=rec_u, H=H, acc_unknown_clu=acc_u,
                nmi=float(normalized_mutual_info_score(ye, final)),
                n_unknown_cat=len(uc), n_unknown_cat_used_eval=int(len(set(pred[np.isin(pred, uc)]))),
                acc_unknown_clu_m2o_diag=acc_u_m2o)


def comp(la, ya, K):
    return [np.bincount(ya[la == q], minlength=5).tolist() for q in range(K)]


def diag(cnt, vmap, known):
    cnt = np.array(cnt)
    tot = cnt.sum()
    claimed = {c: sorted(q for q, v in vmap.items() if v == ci) for ci, c in enumerate(known)}
    correct = {c: int(sum(cnt[q].argmax() == c for q in qs)) for c, qs in claimed.items()}
    # fraction of known-class T_adapt windows that fall in clusters claimed by their class (diagnostic)
    cover = {c: float(cnt[qs, c].sum() / max(cnt[:, c].sum(), 1)) for c, qs in claimed.items()}
    claimed_comp = {c: cnt[qs].sum(0).tolist() for c, qs in claimed.items()}
    return dict(n_claimed={str(c): len(qs) for c, qs in claimed.items()},
                claimed={str(c): qs for c, qs in claimed.items()},
                n_claimed_majority_correct={str(c): v for c, v in correct.items()},
                claimed_composition={str(c): v for c, v in claimed_comp.items()},
                known_coverage={str(c): v for c, v in cover.items()},
                n_unknown_clusters=int(cnt.shape[0] - len(vmap)),
                n_unknown_clusters_majority_known=int(sum(cnt[q].argmax() in known for q in range(cnt.shape[0]) if q not in vmap)))


def run_K(Ss, Sa, Se, d, K, seed, tau):
    ya, known = d['ya'], d['known']
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, Eu = energy_matrix(Sa, la, K, P, seed)
    pe = nearest(Se, cent)
    cnt = comp(la, ya, K)
    purity = float(sum(max(r) for r in cnt) / len(ya))
    mo, fb = match_MO(E, tau)
    maps = dict(OO=match_OO(E), MO=mo, MOnotau=match_MOnotau(E),
                D_MO=match_D_MO(la, ya, K, known), D_OO=match_D_OO(la, ya, K, known))
    res = dict(K=K, purity=purity, sizes=np.bincount(la, minlength=K).tolist(), composition=cnt,
               E=E.tolist(), E_u=Eu.tolist(), cstar=E.argmin(1).tolist(), e=E.min(1).tolist(),
               MO_fallback=fb, eval_cluster_counts=np.bincount(pe, minlength=K).tolist())
    for tag, vm in maps.items():
        res[tag] = dict(vmap={str(q): v for q, v in vm.items()}, eval=evaluate(pe, d['ye'], vm, K, known, d['unknown']),
                        diag=diag(cnt, vm, known))
    return res


def job(args):
    sp, seed = args
    t0 = time.time()
    d = load(sp)
    Ss, Sa, Se = deshift(d['Xs'], d['Xa'], d['Xe'])
    tau_s, loio = tau_source(Ss, d)
    out = dict(split=sp, seed=seed, tau_s=tau_s, tau=TAU_FACTOR * tau_s, loio=loio,
               n=dict(adapt=len(Sa), eval=len(Se)))
    for K in KS:
        t1 = time.time()
        out[f'K{K}'] = run_K(Ss, Sa, Se, d, K, seed, TAU_FACTOR * tau_s)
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
