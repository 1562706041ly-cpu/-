# -*- coding: utf-8 -*-
"""merge-k-v1: 只改方法 v1 第 3 步 (未知簇合并) 的三个规则。见 decisions_prerun_merge.md。"""
import json
from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import guide2 as G
import mv1
import v33
import v34

K = 10


def groups_from_D(U, D, mode, rho):
    m = len(U)
    if m <= 1:
        return {q: i for i, q in enumerate(U)}, m
    Z = linkage(squareform(D, checks=False), method='average')
    if mode == 'R0':
        f = fcluster(Z, t=rho, criterion='distance')
    elif mode == 'A':
        f = fcluster(Z, t=min(3, m), criterion='maxclust') if m >= 3 else np.arange(1, m + 1)
    else:                                   # B
        if m <= 2:
            f = np.arange(1, m + 1)
        else:
            best = None
            for g in range(2, m):
                ff = fcluster(Z, t=g, criterion='maxclust')
                if len(set(ff)) < 2 or len(set(ff)) > m - 1:
                    continue
                s = silhouette_score(D, ff, metric='precomputed')
                if best is None or s > best[0] + 1e-12:
                    best = (s, ff)
            f = best[1] if best else np.arange(1, m + 1)
    order = {}
    for g in f:
        order.setdefault(int(g), len(order))
    return {q: order[int(g)] for q, g in zip(U, f)}, len(order)


def run(sp, seed, Fs, Ft):
    m = mv1.split_meta(sp)
    part = m['part']
    Xs, Xa, Xe = mv1.standardize(np.asarray(Fs, float), np.asarray(Ft[part == 0], float), np.asarray(Ft[part == 1], float))
    d = dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=m['ys'], lab=m['lab'], ya=m['ya'], ye=m['ye'], inst_s=m['inst_s'],
             known=m['known'], unknown=m['unknown'])
    Ss, Sa, Se = v33.deshift(Xs, Xa, Xe)
    rho, _ = v34.rho_source(Ss, d, seed)
    r = v34.run_K(Ss, Sa, Se, d, K, seed, rho)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    la = km.labels_
    assert v33.comp(la, m['ya'], K) == r['composition']
    pe = v33.nearest(Se, km.cluster_centers_)
    vmap = {int(q): v for q, v in r['OT']['vmap'].items()}
    U = sorted(q for q in range(K) if q not in vmap)
    sub = v34.subsamples(Sa, la, K, seed)
    D = np.zeros((len(U), len(U)))
    for a in range(len(U)):
        for b in range(a + 1, len(U)):
            D[a, b] = D[b, a] = v33.energy(sub[U[a]], sub[U[b]])
    cnt = v33.comp(la, m['ya'], K)
    out = {}
    for mode in ('R0', 'A', 'B'):
        g, ng = groups_from_D(U, D, mode, rho)
        ev = v34.evaluate_g(pe, m['ye'], vmap, g, m['known'], m['unknown'])
        md = v34.merge_diag(cnt, g, m['known'])
        out[mode] = dict(eval=ev, n_groups=ng, n_mixed=md['n_mixed_unknown_unknown'])
    ref = r['OT']['eval']
    assert all(abs(out['R0']['eval'][k] - ref[k]) < 1e-12 for k in ref), 'R0 与方法 v1 不一致'
    out['m_unknown_clusters'] = len(U)
    return out


def main():
    rows = []
    for rep in ('handcraft', 'S3-G2'):
        for sp in mv1.SPL:
            Fs, Ft = G.handcraft(sp)
            for seed in (0, 1, 2):
                if rep == 'S3-G2':
                    _, _, Cs, Ct = g2feat(sp, seed, Fs, Ft)
                    o = run(sp, seed, Cs, Ct)
                else:
                    o = run(sp, seed, Fs, Ft)
                o.update(rep=rep, split=sp, seed=seed)
                rows.append(o)
                print(rep, sp, seed, ' '.join(f"{k}:clu={o[k]['eval']['acc_unknown_clu']:.3f}/g={o[k]['n_groups']}" for k in ('R0', 'A', 'B')), flush=True)
    json.dump(rows, open('results_merge.json', 'w'), indent=1, default=float)
    L = ['表示       规则  H      未知聚类准确率  NMI    组数分布(真实=3)            混合组/运行']
    for rep in ('handcraft', 'S3-G2'):
        rs = [r for r in rows if r['rep'] == rep]
        for k in ('R0', 'A', 'B'):
            L.append(f"{rep:10s} {k:4s} {np.mean([r[k]['eval']['H'] for r in rs]):.3f}  "
                     f"{np.mean([r[k]['eval']['acc_unknown_clu'] for r in rs]):.3f}           "
                     f"{np.mean([r[k]['eval']['nmi'] for r in rs]):.3f}  {str(dict(sorted(Counter(r[k]['n_groups'] for r in rs).items()))):28s} "
                     f"{np.mean([r[k]['n_mixed'] for r in rs]):.2f}")
        L.append(f"{rep:10s} 未知簇数(合并前)分布 {dict(sorted(Counter(r['m_unknown_clusters'] for r in rs).items()))}")
    L += ['', '每划分未知聚类准确率 (3 种子平均):']
    for rep in ('handcraft', 'S3-G2'):
        for k in ('R0', 'A', 'B'):
            L.append(f"{rep:10s} {k:3s} " + '  '.join(
                f"{sp}={np.mean([r[k]['eval']['acc_unknown_clu'] for r in rows if r['rep'] == rep and r['split'] == sp]):.3f}"
                for sp in mv1.SPL))
    txt = '\n'.join(L)
    open('summary_merge.txt', 'w', encoding='utf-8').write(txt + '\n')
    print(txt)


def g2feat(sp, seed, Fs, Ft):
    m = mv1.split_meta(sp)
    part = m['part']
    la, vmap, group, dist, h0, (Xs, Xa, Xe), E, Ss, Sa, d = G.v1_decisions(sp, seed, Fs, Ft)
    y, keep = G.pseudo_labels_strict(la, vmap, group, dist, E, Ss, Sa, d, 'S3')
    Ds, Da, De = G.deshift_nol2(Xs, Xa, Xe)
    net, _ = G.train(np.concatenate([Ds[m['lab']], Da[keep]]), np.concatenate([m['ys'][m['lab']], y[keep]]), seed)
    Dt = np.zeros((len(Ft), Ds.shape[1])); Dt[part == 0] = Da; Dt[part == 1] = De
    Es, Et = G.emb(net, Ds), G.emb(net, Dt)
    w = np.sqrt(Ds.shape[1] / Es.shape[1])
    Cs = np.concatenate([Ds, w * Es / (Es.std(0).mean() / Ds.std(0).mean() + 1e-12)], 1)
    Ct = np.concatenate([Dt, w * Et / (Et.std(0).mean() / Dt.std(0).mean() + 1e-12)], 1)
    return Es, Et, Cs, Ct


if __name__ == '__main__':
    main()
