# -*- coding: utf-8 -*-
"""enc-guide-v1: 方法 v1 簇级判定 -> 伪标签 -> SupCon (MLP, 人工特征输入) -> 嵌入 -> 方法 v1。见 decisions_prerun.md。
用法: python guide.py            (18 个运行 + 汇总)"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/projects/sandbox/encv1')
import mv1                      # noqa: E402
import v33                      # noqa: E402
import v34                      # noqa: E402
import baseline as BL           # noqa: E402
from sklearn.cluster import KMeans   # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
K = 10


def handcraft(sp):
    s = np.load(f'{mv1.SPLIT_DIR}/cs_{sp}.npz')
    si, ti = s['meta_src']['pool_index'], s['meta_tgt']['pool_index']
    cols = [BL.names.index(n) for n in BL.kept]
    X = BL.F_all[:, cols].copy()
    for j, n in enumerate(BL.kept):
        if n in BL.LOGSET:
            X[:, j] = np.log(X[:, j])
    return X[si], X[ti]


def deshift_nol2(Xs, Xa, Xe):
    return Xs - Xs.mean(0), Xa - Xa.mean(0), Xe - Xa.mean(0)


def v1_decisions(sp, seed, Fs, Ft):
    """冻结方法 v1 在 T_adapt 上的簇级判定 (与 v34.run_K 相同参数)。"""
    m = mv1.split_meta(sp)
    part = m['part']
    Xs, Xa, Xe = mv1.standardize(Fs, Ft[part == 0], Ft[part == 1])
    d = dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=m['ys'], lab=m['lab'], ya=m['ya'], ye=m['ye'], inst_s=m['inst_s'],
             known=m['known'], unknown=m['unknown'])
    Ss, Sa, Se = v33.deshift(Xs, Xa, Xe)
    rho, _ = v34.rho_source(Ss, d, seed)
    r = v34.run_K(Ss, Sa, Se, d, K, seed, rho)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    la, cent = km.labels_, km.cluster_centers_
    assert v33.comp(la, m['ya'], K) == r['composition'], 'KMeans 重拟合与 run_K 不一致'
    vmap = {int(q): v for q, v in r['OT']['vmap'].items()}
    group = {int(q): v for q, v in r['OT']['group'].items()}
    dist = np.linalg.norm(Sa - cent[la], axis=1)
    return la, vmap, group, dist, r['OT']['eval'], (Xs, Xa, Xe), np.array(r['E']), Ss, Sa, d


def pseudo_labels_strict(la, vmap, group, dist, E, Ss, Sa, d, mode):
    """mode: S1 / S2 / S3 (decisions_prerun_v2.md). 未知部分与 v1 相同。"""
    y = np.array([vmap[q] if q in vmap else 2 + group[q] for q in la])
    keep = np.zeros(len(la), bool)
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in d['known']]
    best = {c: min([q for q in vmap if vmap[q] == c], key=lambda q: (E[q, c], q)) for c in set(vmap.values())}
    for q in range(K):
        ix = np.where(la == q)[0]
        if not len(ix):
            continue
        if q not in vmap:                                   # 未知簇: 同 v1
            keep[ix[dist[ix] <= np.median(dist[ix])]] = True
            continue
        c = vmap[q]
        if mode in ('S1', 'S3') and q != best[c]:
            continue
        if mode == 'S1':
            keep[ix[dist[ix] <= np.median(dist[ix])]] = True
        else:                                               # S2 / S3: 到 P_c 最近邻余弦相似度最高的 30 %
            sim = (Sa[ix] @ P[c].T).max(1)
            n = max(1, int(np.ceil(0.3 * len(ix))))
            keep[ix[np.argsort(-sim, kind='stable')[:n]]] = True
    return y, keep


def pseudo_labels(la, vmap, group, dist):
    y = np.array([vmap[q] if q in vmap else 2 + group[q] for q in la])
    keep = np.zeros(len(la), bool)
    for q in range(K):
        ix = np.where(la == q)[0]
        if len(ix):
            keep[ix[dist[ix] <= np.median(dist[ix])]] = True
    return y, keep


class Enc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Linear(256, 128))
        self.h = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(128, 128))

    def forward(self, x):
        return self.f(x)


def supcon(z, y, t=0.1):
    z = F.normalize(z, dim=1)
    sim = z @ z.T / t
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    cnt = pos.sum(1)
    ok = cnt > 0
    return -((logp * pos).sum(1)[ok] / cnt[ok]).mean()


def aug(x):
    return x * (torch.rand_like(x) > 0.2).float() + 0.1 * torch.randn_like(x)


def train(Xtr, ytr, seed, steps=300, per=16):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Enc(Xtr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    labs = np.unique(ytr)
    idx = {c: np.where(ytr == c)[0] for c in labs}
    for _ in range(steps):
        b = np.concatenate([g.choice(idx[c], per, replace=len(idx[c]) < per) for c in labs])
        yb = torch.as_tensor(np.concatenate([ytr[b], ytr[b]]))
        xb = X[b]
        z = net.h(net(torch.cat([aug(xb), aug(xb)])))
        loss = supcon(z, yb)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, float(loss.item())


@torch.no_grad()
def emb(net, X):
    return net(torch.as_tensor(X, dtype=torch.float32)).numpy()


def ratio(sp, Fs, Ft):
    m = mv1.split_meta(sp)
    part = m['part']
    Xs, Xa, Xe = mv1.standardize(Fs.astype(float), Ft[part == 0].astype(float), Ft[part == 1].astype(float))
    Ss, Sa, _ = v33.deshift(Xs, Xa, Xe)
    rng = np.random.default_rng(0)
    P = [Ss[m['lab'] & (m['ys'] == k)] for k in m['known']]
    sub = lambda A: A[rng.choice(len(A), min(300, len(A)), replace=False)]
    same = np.mean([v33.energy(sub(Sa[m['ya'] == k]), P[i]) for i, k in enumerate(m['known'])])
    unk = np.mean([min(v33.energy(sub(Sa[m['ya'] == u]), p) for p in P) for u in m['unknown']])
    return float(unk / same)


def one(sp, seed, mode):
    Fs, Ft = handcraft(sp)
    m = mv1.split_meta(sp)
    part = m['part']
    la, vmap, group, dist, h0, (Xs, Xa, Xe), E, Ss, Sa, d = v1_decisions(sp, seed, Fs, Ft)
    ypl, keep = pseudo_labels_strict(la, vmap, group, dist, E, Ss, Sa, d, mode)
    # 伪标签质量 (诊断, 用真实标签): 已知伪标签正确率; 未知伪标签中真未知占比
    ya = m['ya']
    kn_pl = keep & (ypl < 2)
    pl_known_acc = float((np.array(m['known'])[ypl[kn_pl]] == ya[kn_pl]).mean()) if kn_pl.any() else float('nan')
    un_pl = keep & (ypl >= 2)
    pl_unk_true = float(np.isin(ya[un_pl], m['unknown']).mean()) if un_pl.any() else float('nan')
    Ds, Da, De = deshift_nol2(Xs, Xa, Xe)
    Xtr = np.concatenate([Ds[m['lab']], Da[keep]])
    ytr = np.concatenate([m['ys'][m['lab']], ypl[keep]])
    net, loss = train(Xtr, ytr, seed)
    Dt = np.zeros((len(Ft), Ds.shape[1])); Dt[part == 0] = Da; Dt[part == 1] = De
    Es, Et = emb(net, Ds), emb(net, Dt)
    g1 = mv1.run(sp, seed, Es, Et)
    w = np.sqrt(Ds.shape[1] / Es.shape[1])
    std_s, std_t = Ds.std(0).mean(), Dt.std(0).mean()
    Cs = np.concatenate([Ds, w * Es / (Es.std(0).mean() / std_s + 1e-12)], 1)
    Ct = np.concatenate([Dt, w * Et / (Et.std(0).mean() / std_t + 1e-12)], 1)
    g2 = mv1.run(sp, seed, Cs, Ct)
    return dict(split=sp, seed=seed, mode=mode, H0=h0, G1=g1['OT'], G2=g2['OT'], purity_G1=g1['purity'], n_known_pl=int(kn_pl.sum()),
                n_train=int(len(ytr)), n_labels=int(len(np.unique(ytr))), loss=loss,
                pl_known_acc=pl_known_acc, pl_unk_true=pl_unk_true,
                ratio_H0=ratio(sp, Fs, Ft) if seed == 0 else None, ratio_G1=ratio(sp, Es, Et) if seed == 0 else None)


def main():
    ref = {(r['split'], r['seed']): r for r in json.load(open(f'{OUT}/results_guide.json'))}
    rows = []
    for mode in ('S1', 'S2', 'S3'):
        for sp in mv1.SPL:
            for seed in (0, 1, 2):
                r = one(sp, seed, mode)
                rows.append(r)
                print(f"{mode} {sp} s{seed} H0={r['H0']['H']:.3f} v1G1={ref[(sp, seed)]['G1']['H']:.3f} "
                      f"new={r['G1']['H']:.3f} (known PL n={r['n_known_pl']}, acc {r['pl_known_acc']:.2f})", flush=True)
    json.dump(rows, open(f'{OUT}/results_guide_v2.json', 'w'), indent=1)
    keys = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']
    L = ['arm          ' + '  '.join(f'{k:>15s}' for k in keys) + '   >=H0  严格高/同/低(vs H0)  已知PL正确率  已知PL数']
    def line(name, rs, key):
        v = '  '.join(f"{np.mean([r[key][k] for r in rs]):15.3f}" for k in keys)
        dd = np.array([r[key]['H'] - r['H0']['H'] for r in rs])
        return f"{name:12s} {v}   {int((dd >= -1e-12).sum())}/18  {int((dd > 1e-9).sum())}/{int((abs(dd) <= 1e-9).sum())}/{int((dd < -1e-9).sum())}"
    base = list(ref.values())
    L.append(line('H0', base, 'H0'))
    L.append(line('v1-G1', base, 'G1') + f"   {np.mean([r['pl_known_acc'] for r in base]):.3f}")
    for mode in ('S1', 'S2', 'S3'):
        rs = [r for r in rows if r['mode'] == mode]
        L.append(line(f'{mode}-G1', rs, 'G1') + f"   {np.mean([r['pl_known_acc'] for r in rs]):.3f}   {np.mean([r['n_known_pl'] for r in rs]):.0f}")
        L.append(line(f'{mode}-G2', rs, 'G2'))
    L += ['', '每划分 H (G1, 3 种子平均):']
    L.append('H0     ' + '  '.join(f"{sp}={np.mean([r['H0']['H'] for r in base if r['split'] == sp]):.3f}" for sp in mv1.SPL))
    L.append('v1     ' + '  '.join(f"{sp}={np.mean([r['G1']['H'] for r in base if r['split'] == sp]):.3f}" for sp in mv1.SPL))
    for mode in ('S1', 'S2', 'S3'):
        L.append(f'{mode}     ' + '  '.join(f"{sp}={np.mean([r['G1']['H'] for r in rows if r['mode'] == mode and r['split'] == sp]):.3f}" for sp in mv1.SPL))
    txt = '\n'.join(L)
    open(f'{OUT}/summary_guide_v2.txt', 'w', encoding='utf-8').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
