"""Step 4: exploratory label-free baseline on handcrafted features (see prereg_step4.md)."""
import json
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.linalg import fractional_matrix_power
from common import *
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, normalized_mutual_info_score

SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
KS = range(3, 9)
LOG_R_ITEMS = ('b4', 'b5', 'b6', 'b7', 'b8', 'c4_kurt', 'd2', 'd3', 'd4', 'd6', 'd7', 'd8', 'e1', 'e2',
               'e3_envkurt', 'e4', 'f1', 'f2', 'g1', 'g2')

z = np.load(f'{ROOT}/features_cs_v1.npz')
F_all, names = z['F'], list(z['names'])
DOMAIN = z['domain']
TYPE = dict(zip(names, z['type']))
GROUP = dict(zip(names, z['group']))
ITEM = dict(zip(names, z['item']))
STAR = dict(zip(names, z['star']))
kept = json.load(open(f'{ROOT}/kept_features_cs_v1.json'))['kept']


def log_set():
    out, skipped = set(), []
    for n in names:
        it = ITEM[n]
        want = TYPE[n] == 'A' or any(it == p or it.startswith(p + '_') for p in LOG_R_ITEMS)
        if want:
            if np.all(F_all[:, names.index(n)] > 0):
                out.add(n)
            else:
                skipped.append(n)
    return out, skipped


LOGSET, LOG_SKIPPED = log_set()


def subsets():
    k = kept
    s1 = [n for n in k if GROUP[n] in 'bc' or (GROUP[n] == 'a' and ITEM[n] != 'a1')]
    s2 = s1 + [n for n in k if GROUP[n] == 'd']
    s3 = s2 + [n for n in k if GROUP[n] == 'e']
    s4 = s3 + [n for n in k if GROUP[n] in 'fg']
    order = {n: i for i, n in enumerate(k)}
    srt = lambda L: sorted(L, key=order.get)
    return dict(full=list(k), A_only=[n for n in k if TYPE[n] == 'A'], R_only=[n for n in k if TYPE[n] == 'R'],
                abl1_short=srt(s1), abl2_order=srt(s2), abl3_env=srt(s3), abl4_elec_cross=srt(s4),
                abl5_nostar=[n for n in k if not STAR[n]])


def prepare(feat, src_idx, ta_idx, te_idx, uselog=True):
    cols = [names.index(n) for n in feat]
    X = F_all[:, cols].copy()
    for j, n in enumerate(feat):
        if uselog and n in LOGSET:
            X[:, j] = np.log(X[:, j])
    isA = np.array([TYPE[n] == 'A' for n in feat])
    Xs, Xa, Xe = X[src_idx], X[ta_idx], X[te_idx]
    ms, ss = Xs.mean(0), Xs.std(0)
    ss[ss == 0] = 1
    ma, sa = Xa.mean(0), Xa.std(0)
    sa[sa == 0] = 1
    # A: per-domain; R: common source scaling
    mt = np.where(isA, ma, ms)
    st = np.where(isA, sa, ss)
    return (Xs - ms) / ss, (Xa - mt) / st, (Xe - mt) / st


def coral(Xs, Xa, Xe):
    d = Xs.shape[1]
    Cs = np.cov(Xs, rowvar=False) + np.eye(d)
    Ct = np.cov(Xa, rowvar=False) + np.eye(d)
    W = np.real(fractional_matrix_power(Ct, -0.5) @ fractional_matrix_power(Cs, 0.5))
    mu = Xa.mean(0)
    return (Xa - mu) @ W + mu, (Xe - mu) @ W + mu


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def evaluate(cent, lab_a, Xe, ye, known_map, known, unknown):
    """known_map: dict cluster -> known label."""
    de = ((Xe[:, None, :] - cent[None]) ** 2).sum(-1)
    ce = de.argmin(1)
    pred_known = np.array([known_map.get(c, -1) for c in ce])
    isk = np.isin(ye, known)
    acc_k = float((pred_known[isk] == ye[isk]).mean())
    rec_u = float((pred_known[~isk] == -1).mean())
    H = 0.0 if acc_k + rec_u == 0 else 2 * acc_k * rec_u / (acc_k + rec_u)
    # unknown clustering accuracy
    uc = [c for c in range(len(cent)) if c not in known_map]
    yu, cu = ye[~isk], ce[~isk]
    if uc:
        M = np.array([[np.sum((cu == c) & (yu == u)) for u in unknown] for c in uc])
        r, cidx = linear_sum_assignment(-M)
        acc_u = float(M[r, cidx].sum() / len(yu))
    else:
        acc_u = 0.0
    nmi = float(normalized_mutual_info_score(ye, ce))
    return dict(acc_known=acc_k, rec_unknown=rec_u, H=H, acc_unknown_clu=acc_u, nmi=nmi)


def run_one(Xs, ys, lab, Xa, ya, Xe, ye, K, seed, known, unknown):
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Xa)
    cent, la = km.cluster_centers_, km.labels_
    proto = np.stack([Xs[lab & (ys == k)].mean(0) for k in known])
    cost = np.array([[1 - cos(c, p) for p in proto] for c in cent])
    r, c = linear_sum_assignment(cost)
    dep_map = {int(ri): int(known[ci]) for ri, ci in zip(r, c)}
    cnt = np.array([[np.sum((la == q) & (ya == k)) for k in known] for q in range(K)])
    r2, c2 = linear_sum_assignment(-cnt)
    d_map = {int(ri): int(known[ci]) for ri, ci in zip(r2, c2)}
    maj = [np.bincount(ya[la == q], minlength=5).argmax() if np.any(la == q) else -1 for q in range(K)]
    purity = float(sum(np.bincount(ya[la == q], minlength=5).max() for q in range(K) if np.any(la == q)) / len(ya))
    match_ok = int(sum(maj[q] == k for q, k in dep_map.items()))
    out = dict(K=K, purity_adapt=purity, match_correct=match_ok, match_equals_D=int(dep_map == d_map))
    out['deploy'] = evaluate(cent, la, Xe, ye, dep_map, known, unknown)
    out['D'] = evaluate(cent, la, Xe, ye, d_map, known, unknown)
    return out


def split_job(sp):
    t0 = time.time()
    s = np.load(f'{SPLITS}/cs_{sp}.npz')
    src_idx = s['meta_src']['pool_index']
    tgt_idx = s['meta_tgt']['pool_index']
    ys, lab, yt, part = s['y_src'], s['lab_src'], s['y_tgt'], s['part_tgt']
    known, unknown = list(s['known_labels']), list(s['unknown_labels'])
    assert np.all(DOMAIN[src_idx] == '100') and np.all(DOMAIN[tgt_idx] == '50')
    ta, te = tgt_idx[part == 0], tgt_idx[part == 1]
    ya, ye = yt[part == 0], yt[part == 1]
    res = {}
    variants = [(n, f, True) for n, f in subsets().items()] + [('full_nolog', kept, False)]
    for vname, feat, uselog in variants:
        Xs, Xa, Xe = prepare(feat, src_idx, ta, te, uselog)
        for cname in ('none', 'coral'):
            if cname == 'coral':
                Xa_, Xe_ = coral(Xs, Xa, Xe)
            else:
                Xa_, Xe_ = Xa, Xe
            align = {}
            for k in known:
                ps = Xs[lab & (ys == k)].mean(0)
                align[f'cos_src{k}_tgt{k}'] = cos(ps, Xa_[ya == k].mean(0))
            align['cos_src0_tgt1'] = cos(Xs[lab & (ys == known[0])].mean(0), Xa_[ya == known[1]].mean(0))
            align['cos_src1_tgt0'] = cos(Xs[lab & (ys == known[1])].mean(0), Xa_[ya == known[0]].mean(0))
            runs = {'oracleK': [], 'silK': []}
            for seed in SEEDS:
                runs['oracleK'].append(run_one(Xs, ys, lab, Xa_, ya, Xe_, ye, 5, seed, known, unknown))
                sil = {}
                for K in KS:
                    lbl = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Xa_)
                    sil[K] = float(silhouette_score(Xa_, lbl))
                Kb = max(sil, key=sil.get)
                r = run_one(Xs, ys, lab, Xa_, ya, Xe_, ye, Kb, seed, known, unknown)
                r['silhouette'] = sil
                runs['silK'].append(r)
            res[f'{vname}|{cname}'] = dict(n_feat=len(feat), align=align, runs=runs)
    print(sp, 'done', round(time.time() - t0, 1), flush=True)
    return sp, res


def main():
    import multiprocessing as mp
    import os
    os.environ['OMP_NUM_THREADS'] = '1'
    todo = [s for s in SPL if not os.path.exists(f'{ROOT}/tmp_bl/{s}.json')]
    os.makedirs(f'{ROOT}/tmp_bl', exist_ok=True)
    with mp.Pool(6) as pool:
        for sp, r in pool.imap_unordered(split_job, todo):
            json.dump(r, open(f'{ROOT}/tmp_bl/{sp}.json', 'w'))
    out = {s: json.load(open(f'{ROOT}/tmp_bl/{s}.json')) for s in SPL}
    json.dump(dict(log_set=sorted(LOGSET), log_skipped=LOG_SKIPPED, subsets={k: len(v) for k, v in subsets().items()},
                   results=out), open(f'{ROOT}/baseline_cs_v1.json', 'w'))
    print('saved')


if __name__ == '__main__':
    main()
