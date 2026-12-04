# EXPLORATORY (cluster-etf). "Cluster first, then ETF" on frozen features (Motor-2 100 % cross-installation splits).
# Reuses rescreen.py loading (load_e0p, load_hc), fusion (build_space) and metrics (KR.openset_metrics,
# DC.cluster_acc with fixed known centres). T_adapt labels: diagnostics only. T_eval: evaluation only.
# All hyperparameters fixed a priori (below); no tuning.
import os, sys, csv, time, json
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{here}/../rescreen/code')
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
import rescreen as RS
import da_common as DC
import kr_modules as KR

torch.set_num_threads(4)
KNOWN = [0, 1]
SPLITS = RS.SPLITS
SEEDS = [0, 1, 2]
l2n = DC.l2n
# ---------------- fixed a priori ----------------
K = 5                 # clusters = 2 known + 3 unknown
N_INIT = 10           # k-means restarts (k-means++ init, random_state = run seed)
ETF_D = 16            # simplex ETF, 5 vertices in R^16 (DC.make_etf, seed 0)
HID = 64              # MLP: in -> 64 (ReLU) -> 16, output L2-normalised
TEMP = 0.1            # cosine-softmax temperature
EPOCHS = 300          # full passes, minibatch 128, Adam lr 1e-3, weight decay 1e-4
BS, LR, WD = 128, 1e-3, 1e-4
# loss = CE(labelled source batch) + confidence-weighted mean CE(T_adapt batch) [+ LAM_KEEP * keep term]
R_RECL = 100          # B2: re-cluster in head output space every 100 epochs (at 100, 200)
LAM_KEEP = 0.1        # B3: within-batch pairwise-cosine preservation weight
# confidence weight of a T_adapt window: w = 1 - d1/d2 (d1, d2 = Euclidean distance to nearest / 2nd nearest centroid)


def kmeans5(X, seed):
    km = KMeans(K, n_init=N_INIT, random_state=seed).fit(X)
    return km


def match_known(C, mu):
    """Hungarian on cosine distance (2 known source centres x 5 cluster centroids). Returns cluster->vertex map."""
    cost = 1 - mu @ l2n(C).T                       # (2, 5)
    r, c = linear_sum_assignment(cost)
    vmap = -np.ones(len(C), int)
    for i, j in zip(r, c):
        vmap[j] = KNOWN[i]
    nxt = 2
    for j in range(len(C)):
        if vmap[j] < 0:
            vmap[j] = nxt; nxt += 1
    return vmap


def conf_weight(X, C):
    d = np.sqrt(((X[:, None] - C[None]) ** 2).sum(-1))
    ds = np.sort(d, 1)
    return 1 - ds[:, 0] / np.maximum(ds[:, 1], 1e-12)


class Head(torch.nn.Module):
    def __init__(s, din, seed):
        super().__init__()
        torch.manual_seed(seed)
        s.f = torch.nn.Sequential(torch.nn.Linear(din, HID), torch.nn.ReLU(), torch.nn.Linear(HID, ETF_D))

    def forward(s, x):
        return torch.nn.functional.normalize(s.f(x), dim=1)


def train_head(Fs_l, ys_l, Fa, ta, wa, M, seed, keep=False, recluster=False):
    """Fs_l/ys_l: labelled source windows (target vertex = class). Fa, ta, wa: T_adapt windows, cluster target vertex,
    confidence weight. Returns head and final (ta, wa) (changed only by B2 re-clustering)."""
    g = torch.Generator().manual_seed(seed)
    h = Head(Fs_l.shape[1], seed)
    opt = torch.optim.Adam(h.parameters(), lr=LR, weight_decay=WD)
    Mt = torch.tensor(M, dtype=torch.float32)
    Xs = torch.tensor(Fs_l, dtype=torch.float32); Ys = torch.tensor(ys_l, dtype=torch.long)
    Xa = torch.tensor(Fa, dtype=torch.float32)
    ta, wa = ta.copy(), wa.copy()
    ns, na = len(Xs), len(Xa)
    nb = int(np.ceil(na / BS))
    bs_s = int(np.ceil(ns / nb))
    for ep in range(EPOCHS):
        if recluster and ep > 0 and ep % R_RECL == 0:
            with torch.no_grad():
                Za = h(Xa).numpy().astype(np.float64)
            km = kmeans5(Za, seed)
            Cz = l2n(km.cluster_centers_)
            r, c = linear_sum_assignment(-(Cz @ M.T))       # cluster -> vertex (max cosine), 5x5
            vm = np.empty(K, int); vm[r] = c
            ta = vm[km.labels_]; wa = conf_weight(Za, km.cluster_centers_)
        Ta, Wa = torch.tensor(ta, dtype=torch.long), torch.tensor(wa, dtype=torch.float32)
        pa = torch.randperm(na, generator=g); ps = torch.randperm(ns, generator=g)
        for b in range(nb):
            ia = pa[b * BS:(b + 1) * BS]; is_ = ps[(b * bs_s) % ns:(b * bs_s) % ns + bs_s]
            zs, za = h(Xs[is_]), h(Xa[ia])
            ce_s = torch.nn.functional.cross_entropy(zs @ Mt.T / TEMP, Ys[is_])
            ce_a = torch.nn.functional.cross_entropy(za @ Mt.T / TEMP, Ta[ia], reduction='none')
            w = Wa[ia]
            loss = ce_s + (w * ce_a).sum() / w.sum().clamp_min(1e-8)
            if keep:
                xin = torch.cat([Xs[is_], Xa[ia]]); zz = torch.cat([zs, za])
                xin = torch.nn.functional.normalize(xin, dim=1)
                loss = loss + LAM_KEEP * ((xin @ xin.T - zz @ zz.T) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return h, ta, wa


def eff_rank(Z):
    Zc = Z - Z.mean(0)
    s = np.linalg.svd(Zc, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def scatter_ratio(Z, lab):
    mu = Z.mean(0)
    sw = sum(((Z[lab == k] - Z[lab == k].mean(0)) ** 2).sum() for k in np.unique(lab))
    sb = sum((lab == k).sum() * ((Z[lab == k].mean(0) - mu) ** 2).sum() for k in np.unique(lab))
    return float(sw / max(sb, 1e-12))


def n_distinct_unknown(y, raw):
    """How many of the 3 true unknown classes have a majority prediction that is an unknown id, with distinct ids."""
    maj = []
    for u in (2, 3, 4):
        if (y == u).any():
            v, c = np.unique(raw[y == u], return_counts=True)
            m = int(v[c.argmax()])
            if m >= 2:
                maj.append(m)
    return len(set(maj))


def evaluate(ye, raw):
    op = KR.openset_metrics(ye, raw, KNOWN)
    m2 = DC.cluster_acc(ye, raw, KNOWN, True)[0]
    return dict(KNO=op['known_acc'], UNK=op['unk_recall'], H=op['H'], ucAcc=m2['new'], NMI=m2['nmi'],
                distinct_ev=n_distinct_unknown(ye, raw))


def run_space(D, H, sp, seed, s):
    Fs, Fa, Fe = RS.build_space(D, H, sp)
    lab = D['lab'].astype(bool)
    ys, ya, ye = D['y_src'], D['y_ad'], D['y_ev']
    mu = DC.class_centers(Fs[lab], ys[lab], 2)
    km = kmeans5(Fa, seed)
    C = km.cluster_centers_
    vmap = match_known(C, mu)
    ta = vmap[km.labels_]
    wa = conf_weight(Fa, C)
    # ---- diagnostics on clusters (T_adapt labels, diagnostic only)
    pur = sum(np.bincount(ya[km.labels_ == k]).max() for k in range(K) if (km.labels_ == k).any()) / len(ya)
    maj = {k: int(np.bincount(ya[km.labels_ == k], minlength=5).argmax()) for k in range(K)}
    matched = {int(vmap[k]): maj[k] for k in range(K) if vmap[k] < 2}
    match_ok = bool(matched.get(0) == 0 and matched.get(1) == 1)
    # unknown true classes whose T_adapt majority cluster is a distinct unknown cluster
    dist_ad = n_distinct_unknown(ya, ta)
    diag = dict(purity=pur, match_ok=match_ok, match_maj=f'{matched.get(0)},{matched.get(1)}', clu_maj='|'.join(f'{maj[k]}:{(km.labels_ == k).sum()}' for k in range(K)), distinct_ad=dist_ad,
                w_mean=float(wa.mean()))
    rows = []
    # B0
    raw0 = vmap[km.predict(Fe)]
    m = evaluate(ye, raw0); m.update(method='B0', **diag)
    m.update(sr_in=scatter_ratio(Fa, ta), er_in=eff_rank(Fa))
    rows.append(m)
    for name, kw in (('B1', {}), ('B2', dict(recluster=True)), ('B3', dict(keep=True))):
        M = DC.make_etf(K, ETF_D, seed=0).astype(np.float64)
        h, ta_f, wa_f = train_head(Fs[lab], ys[lab], Fa, ta, wa, M, seed, **kw)
        with torch.no_grad():
            Za = h(torch.tensor(Fa, dtype=torch.float32)).numpy().astype(np.float64)
            Ze = h(torch.tensor(Fe, dtype=torch.float32)).numpy().astype(np.float64)
        raw = (Ze @ M.T).argmax(1)
        pa = (Za @ M.T).argmax(1)
        m = evaluate(ye, raw)
        m.update(method=name, **diag)
        m.update(agree_B0_ev=float((raw == raw0).mean()), agree_tgt_ad=float((pa == ta).mean()),
                 sr_out=scatter_ratio(Za, ta_f), er_out=eff_rank(Za), sr_in=scatter_ratio(Fa, ta_f), er_in=eff_rank(Fa),
                 ad_KNO_H=KR.openset_metrics(ya, pa, KNOWN)['H'])
        if name == 'B2':
            m['purity_final'] = sum(np.bincount(ya[ta_f == k]).max() for k in range(K) if (ta_f == k).any()) / len(ya)
            m['match_ok_final'] = bool(np.bincount(ya[ta_f == 0], minlength=5).argmax() == 0 and
                                       np.bincount(ya[ta_f == 1], minlength=5).argmax() == 1) if (ta_f == 0).any() and (ta_f == 1).any() else False
        rows.append(m)
    for r in rows:
        r.update(split=s, seed=seed, space=sp)
    return rows


if __name__ == '__main__':
    out = []
    for s in SPLITS:
        for seed in SEEDS:
            t0 = time.time()
            D = RS.load_e0p(s, seed); H = RS.load_hc(s)
            assert (H['y_ad'] == D['y_ad']).all() and (H['y_ev'] == D['y_ev']).all()
            for sp in ('FUS', 'E0p'):
                out += run_space(D, H, sp, seed, s)
            print(s, seed, f'{time.time() - t0:.1f}s', flush=True)
    cols = list(dict.fromkeys(k for r in out for k in r))
    with open(f'{here}/runs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for r in out:
            w.writerow({k: r.get(k) for k in cols})
