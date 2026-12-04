"""enc-cs-v1: handcrafted-feature encoder + de-shifted matching + ETF anchors (design v3.1).

Reads only feat-cs-v1 features and data-cs-v1 split metadata (100 % / 50 %). No 75 % data.
One job = (split, seed): stage 1 once, then branches A, A_ns, B, C, D, C_ns [, B_ns] for K in (5, 7).
"""
import os
import sys
import json
import time
import copy
import numpy as np

FEAT = '/projects/sandbox/feat-cs-v1'
OUT = '/projects/sandbox/enc-cs-v1'
sys.path.insert(0, FEAT)
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
import baseline as BL                      # feat-cs-v1: LOGSET, evaluate, cos, run_one
from common import SPLITS, assert_allowed

SPL = BL.SPL
STEPS, STAGE1, R = 3000, 1000, 250
RECL = list(range(STAGE1, STEPS, R))      # 1000 ... 2750 (8)
TAU = 0.1
LR, WD = 1e-3, 1e-4
NLAB_PER_CLASS, NUNL_SRC, NTGT = 32, 64, 128
SMALL = 0.02


# ---------------------------------------------------------------- data
def load_split(sp):
    s = np.load(assert_allowed(f'{SPLITS}/cs_{sp}.npz'))
    ms, mt = s['meta_src'], s['meta_tgt']
    si, ti = ms['pool_index'], mt['pool_index']
    assert np.all(BL.z['record_key'][si] == ms['record']) and np.all(BL.z['record_key'][ti] == mt['record'])
    assert np.all(BL.DOMAIN[si] == '100') and np.all(BL.DOMAIN[ti] == '50')
    part = s['part_tgt']
    feat = BL.kept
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
             rec_s=ms['record'], rec_a=mt['record'][part == 0],
             known=[int(k) for k in s['known_labels']], unknown=[int(k) for k in s['unknown_labels']])
    assert d['known'] == [0, 1]
    return d


def record_groups(rec):
    groups = {}
    for i, r in enumerate(rec):
        groups.setdefault(r, []).append(i)
    return [np.array(groups[r]) for r in rec]


# ---------------------------------------------------------------- model
class Enc(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.l1 = nn.Linear(d_in, 256)
        self.bn = nn.ModuleList([nn.BatchNorm1d(256, affine=False) for _ in range(2)])  # 0 = source, 1 = target
        self.gamma = nn.Parameter(torch.ones(256))
        self.beta = nn.Parameter(torch.zeros(256))
        self.l2 = nn.Linear(256, 128)
        self.l3 = nn.Linear(128, 64)

    def forward(self, x, dom):
        h = Fn.relu(self.bn[dom](self.l1(x)) * self.gamma + self.beta)
        h = Fn.relu(self.l2(h))
        return Fn.normalize(self.l3(h), dim=1)


def etf(K, dim, seed):
    g = np.random.default_rng(1000 + seed)
    U, _ = np.linalg.qr(g.standard_normal((dim, K)))
    M = np.sqrt(K / (K - 1)) * U @ (np.eye(K) - np.ones((K, K)) / K)
    return torch.tensor(M.T, dtype=torch.float32)          # (K, dim), unit rows


def supcon(z, y):
    sim = z @ z.T / TAU
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    npos = pos.sum(1)
    ok = npos > 0
    return -((logp * pos).sum(1)[ok] / npos[ok]).mean()


def ntxent_terms(za, zp):
    v = torch.cat([za, zp])
    n = len(za)
    sim = v @ v.T / TAU
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool), -1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return Fn.cross_entropy(sim, tgt, reduction='none')


# ---------------------------------------------------------------- helpers
def norm(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def cosv(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@torch.no_grad()
def embed(enc, d):
    enc.eval()
    out = [enc(torch.tensor(d[k], dtype=torch.float32), dom).numpy().astype(np.float64)
           for k, dom in (('Xs', 0), ('Xa', 1), ('Xe', 1))]
    enc.train()
    return out


def evaluate_idx(pred, ye, idx_map, K, known, unknown):
    """Same formulas as feat-cs-v1 baseline.evaluate, on predicted indices."""
    pred_known = np.array([idx_map.get(int(c), -1) for c in pred])
    isk = np.isin(ye, known)
    acc_k = float((pred_known[isk] == ye[isk]).mean())
    rec_u = float((pred_known[~isk] == -1).mean())
    H = 0.0 if acc_k + rec_u == 0 else 2 * acc_k * rec_u / (acc_k + rec_u)
    uc = [c for c in range(K) if c not in idx_map]
    yu, cu = ye[~isk], pred[~isk]
    if uc:
        M = np.array([[np.sum((cu == c) & (yu == u)) for u in unknown] for c in uc])
        r, ci = linear_sum_assignment(-M)
        acc_u = float(M[r, ci].sum() / len(yu))
    else:
        acc_u = 0.0
    return dict(acc_known=acc_k, rec_unknown=rec_u, H=H, acc_unknown_clu=acc_u,
                nmi=float(normalized_mutual_info_score(ye, pred)))


def pl_accuracy(pl, y, K, known):
    """pl: vertex index per window (-1 = excluded). Known vertices 0..1 compared directly,
    unknown vertices mapped one-to-one to unknown classes by Hungarian (diagnostic)."""
    unknown = [c for c in range(5) if c not in known]
    corr_k = int(sum(np.sum((pl == i) & (y == k)) for i, k in enumerate(known)))
    uv = list(range(2, K))
    M = np.array([[np.sum((pl == v) & (y == u)) for u in unknown] for v in uv])
    r, c = linear_sum_assignment(-M)
    corr_u = int(M[r, c].sum())
    isk = np.isin(y, known)
    bin_ok = np.where(isk, np.isin(pl, [0, 1]), pl >= 2)
    return dict(pl_acc=(corr_k + corr_u) / len(y), pl_bin_acc=float(bin_ok.mean()),
                pl_known_acc=float(np.mean([np.mean(pl[y == k] == i) for i, k in enumerate(known)])))


def align_metrics(Zs, Za, d):
    """Diagnostic (uses T_adapt labels)."""
    ys, lab, ya, known = d['ys'], d['lab'], d['ya'], d['known']
    mu_s, mu_t = Zs.mean(0), Za.mean(0)
    out = {}
    for tag, S, A in (('z', Zs, Za), ('zt', norm(Zs - mu_s), norm(Za - mu_t))):
        P = np.stack([S[lab & (ys == k)].mean(0) for k in known])
        T = np.stack([A[ya == k].mean(0) for k in known])
        for i, k in enumerate(known):
            out[f'cos_{tag}_k{k}'] = cosv(P[i], T[i])
        isk = np.isin(ya, known)
        sim = norm(A[isk]) @ norm(P).T
        out[f'nn_acc_{tag}'] = float(np.mean(np.array(known)[sim.argmax(1)] == ya[isk]))
    # class-proportion bias of the domain mean (section 4 risk)
    pis = np.bincount(ys, minlength=5) / len(ys)
    mt_c = np.stack([Za[ya == c].mean(0) for c in range(5)])
    mu_tw = (pis[:, None] * mt_c).sum(0)
    spread = np.mean(np.linalg.norm(mt_c - mu_t, axis=1))
    out['bias_rel'] = float(np.linalg.norm(mu_t - mu_tw) / spread)
    out['shift_rel'] = float(np.linalg.norm(mu_s - mu_t) / spread)
    S = norm(Zs - mu_s)
    A = norm(Za - mu_tw)
    for k in known:
        out[f'cos_ztw_k{k}'] = cosv(S[lab & (ys == k)].mean(0), A[ya == k].mean(0))
    return out


# ---------------------------------------------------------------- clustering / matching
def recluster(Zs, Za, d, K, seed, deshift, label_match, prev_pl):
    ys, lab, ya, known = d['ys'], d['lab'], d['ya'], d['known']
    mu_s, mu_t = Zs.mean(0), Za.mean(0)
    Ss, Sa = (norm(Zs - mu_s), norm(Za - mu_t)) if deshift else (Zs, Za)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    sizes = np.bincount(la, minlength=K)
    small = sizes < SMALL * len(Sa)
    small_logged = small.copy()
    if K != 7:
        small = np.zeros(K, bool)
    elig = [q for q in range(K) if not small[q]]
    proto = np.stack([Ss[lab & (ys == k)].mean(0) for k in known])
    if label_match:
        M = np.array([[np.sum((la == q) & (ya == k)) for k in known] for q in elig])
        r, c = linear_sum_assignment(-M)
    else:
        M = np.array([[1 - cosv(cent[q], p) for p in proto] for q in elig])
        r, c = linear_sum_assignment(M)
    vert = {}
    for ri, ci in zip(r, c):
        vert[elig[ri]] = ci                       # known vertex = index into known
    unk_cl = [q for q in elig if q not in vert]
    free = list(range(2, K))
    if prev_pl is None:
        for q, v in zip(unk_cl, free):
            vert[q] = v
    else:
        pv = sorted(set(int(v) for v in prev_pl if v >= 2))
        if unk_cl and pv:
            O = np.array([[np.sum((la == q) & (prev_pl == v)) for v in pv] for q in unk_cl])
            r2, c2 = linear_sum_assignment(-O)
            for ri, ci in zip(r2, c2):
                vert[unk_cl[ri]] = pv[ci]
        used = set(vert[q] for q in unk_cl if q in vert)
        rest = [v for v in free if v not in used]
        for q in unk_cl:
            if q not in vert:
                vert[q] = rest.pop(0)
    pl = np.array([vert.get(int(q), -1) for q in la])
    dd = np.sqrt(((Sa[:, None, :] - cent[None]) ** 2).sum(-1))
    ds = np.sort(dd, 1)
    w = 1 - ds[:, 0] / np.maximum(ds[:, 1], 1e-12)
    # diagnostics (T_adapt labels)
    maj = {q: int(np.bincount(ya[la == q], minlength=5).argmax()) for q in range(K) if sizes[q] > 0}
    known_cl = {q: v for q, v in vert.items() if v < 2}
    Mo = np.array([[np.sum((la == q) & (ya == k)) for k in known] for q in elig])
    ro, co = linear_sum_assignment(-Mo)
    d_map = {elig[a]: b for a, b in zip(ro, co)}
    diag = dict(purity=float(sum(np.bincount(ya[la == q], minlength=5).max() for q in range(K) if sizes[q] > 0) / len(ya)),
                match_correct=int(sum(maj[q] == known[v] for q, v in known_cl.items())),
                match_equals_D=int(known_cl == d_map),
                n_small=int(small_logged.sum()), excluded_frac=float(np.mean(pl < 0)),
                sizes=sizes.tolist(), mean_w=float(w[pl >= 0].mean()))
    diag.update(pl_accuracy(pl, ya, K, known))
    if prev_pl is not None:
        diag['agree_prev'] = float(np.mean(pl == prev_pl))
    st = dict(cent=cent, la=la, vert=vert, pl=pl, w=w, mu_t=mu_t, deshift=deshift)
    return st, diag


def infer_A(st, Ze, d, K):
    Se = norm(Ze - st['mu_t']) if st['deshift'] else Ze
    known_map = {int(q): d['known'][v] for q, v in st['vert'].items() if v < 2}
    return BL.evaluate(st['cent'], st['la'], Se, d['ye'], known_map, d['known'], d['unknown'])


# ---------------------------------------------------------------- training
class Sampler:
    def __init__(self, d, seed):
        self.rng = np.random.default_rng(seed)
        self.lab_idx = [np.where(d['lab'] & (d['ys'] == k))[0] for k in d['known']]
        self.unl_idx = np.where(~d['lab'])[0]
        self.gs = record_groups(d['rec_s'])
        self.ga = record_groups(d['rec_a'])
        self.na = len(d['Xa'])

    def pos(self, idx, groups):
        out = []
        for i in idx:
            g = groups[i]
            g = g[g != i]
            out.append(self.rng.choice(g))
        return np.array(out)

    def draw(self):
        r = self.rng
        lab = np.concatenate([r.choice(ix, NLAB_PER_CLASS, replace=False) for ix in self.lab_idx])
        unl = r.choice(self.unl_idx, NUNL_SRC, replace=False)
        tg = r.choice(self.na, NTGT, replace=False)
        return lab, unl, self.pos(unl, self.gs), tg, self.pos(tg, self.ga)


class Trainer:
    def __init__(self, d, seed):
        self.d = d
        torch.manual_seed(seed)
        self.enc = Enc(d['Xs'].shape[1])
        self.opt = torch.optim.Adam(self.enc.parameters(), lr=LR, weight_decay=WD)
        self.samp = Sampler(d, seed)
        self.Xs = torch.tensor(d['Xs'], dtype=torch.float32)
        self.Xa = torch.tensor(d['Xa'], dtype=torch.float32)
        self.ylab = torch.tensor(d['ys'])
        self.head, self.V = None, None
        self.pl, self.w = None, None
        self.cw = 0.0

    def step(self):
        lab, unl, unlp, tg, tgp = self.samp.draw()
        nl, nu = len(lab), len(unl)
        zs = self.enc(self.Xs[np.concatenate([lab, unl, unlp])], 0)
        zt = self.enc(self.Xa[np.concatenate([tg, tgp])], 1)
        zl = zs[:nl]
        L_sup = supcon(zl, self.ylab[lab])
        rec = torch.cat([ntxent_terms(zs[nl:nl + nu], zs[nl + nu:]), ntxent_terms(zt[:NTGT], zt[NTGT:])])
        L_rec = rec.mean()
        L = L_sup + L_rec
        if self.pl is not None:
            ztg = zt[:NTGT]
            pl = self.pl[tg]
            keep = pl >= 0
            if self.V is not None:
                lg_s, lg_t = zl @ self.V.T / TAU, ztg[keep] @ self.V.T / TAU
            else:
                lg_s, lg_t = self.head(zl), self.head(ztg[keep])
            ce_s = Fn.cross_entropy(lg_s, self.ylab[lab], reduction='none')     # known labels 0/1 = vertex 0/1
            ce_t = Fn.cross_entropy(lg_t, torch.tensor(pl[keep]), reduction='none') * torch.tensor(
                self.w[tg][keep], dtype=torch.float32)
            L_cls = (ce_s.sum() + ce_t.sum()) / (nl + int(keep.sum()))
            L = L_cls + 0.5 * (L_sup + L_rec)
        self.opt.zero_grad()
        L.backward()
        self.opt.step()
        return float(L.detach())

    @torch.no_grad()
    def predict(self, X, dom):
        self.enc.eval()
        z = self.enc(torch.tensor(X, dtype=torch.float32), dom)
        self.enc.train()
        lg = z @ self.V.T if self.V is not None else self.head(z)
        return lg.argmax(1).numpy()


def run_branch(base, d, K, seed, arm, deshift):
    """arm in B, C, D. Starts from deep copy of stage-1 trainer."""
    tr = copy.deepcopy(base)
    tr.samp.rng = np.random.default_rng(seed + 54321)     # identical batch stream across arms
    if arm == 'B':
        torch.manual_seed(seed + 777)
        tr.head = nn.Linear(64, K)
        tr.opt.add_param_group(dict(params=list(tr.head.parameters()), lr=LR, weight_decay=WD))
    else:
        tr.V = etf(K, 64, seed)
    rounds, prev = [], None
    t = STAGE1
    while t < STEPS:
        Zs, Za, Ze = embed(tr.enc, d)
        info = {'step': t}
        if prev is not None:
            ph = tr.predict(d['Xa'], 1)
            info.update({'head_' + k: v for k, v in pl_accuracy(ph, d['ya'], K, d['known']).items()})
        st, diag = recluster(Zs, Za, d, K, seed, deshift, arm == 'D', prev)
        info.update(diag)
        rounds.append(info)
        tr.pl, tr.w = st['pl'], st['w']
        prev = st['pl']
        for _ in range(R):
            tr.step()
            t += 1
    Zs, Za, Ze = embed(tr.enc, d)
    pe = tr.predict(d['Xe'], 1)
    pa = tr.predict(d['Xa'], 1)
    res = evaluate_idx(pe, d['ye'], {0: d['known'][0], 1: d['known'][1]}, K, d['known'], d['unknown'])
    final_adapt = pl_accuracy(pa, d['ya'], K, d['known'])
    # cross-check: agreement of final head predictions with last pseudo labels
    final_adapt['agree_last_pl'] = float(np.mean(pa == prev))
    return dict(eval=res, rounds=rounds, final_adapt=final_adapt, align_end=align_metrics(Zs, Za, d),
                pred_eval_counts=np.bincount(pe, minlength=K).tolist())


def job(args):
    sp, seed, arms = args
    torch.set_num_threads(1)
    t0 = time.time()
    d = load_split(sp)
    out = dict(split=sp, seed=seed, align_input=align_metrics(d['Xs'], d['Xa'], d))
    tr = Trainer(d, seed)
    Zs, Za, _ = embed(tr.enc, d)
    out['align_step0'] = align_metrics(Zs, Za, d)
    for _ in range(STAGE1):
        tr.step()
    Zs, Za, Ze = embed(tr.enc, d)
    out['align_step1000'] = align_metrics(Zs, Za, d)
    out['t_stage1'] = time.time() - t0
    for K in (5, 7):
        for ds, tag in ((True, 'A'), (False, 'A_ns')):
            st, diag = recluster(Zs, Za, d, K, seed, ds, False, None)
            ev = infer_A(st, Ze, d, K)
            out[f'{tag}|K{K}'] = dict(eval=ev, rounds=[dict(step=STAGE1, **diag)])
            if ds:   # cross-check evaluate_idx == BL.evaluate on A
                Se = norm(Ze - st['mu_t'])
                ce = (((Se[:, None, :] - st['cent'][None]) ** 2).sum(-1)).argmin(1)
                km = {int(q): v for q, v in st['vert'].items() if v < 2}
                ev2 = evaluate_idx(ce, d['ye'], km, K, d['known'], d['unknown'])
                assert all(abs(ev[k] - ev2[k]) < 1e-12 for k in ev), (ev, ev2)
        for arm in arms:
            t1 = time.time()
            a, ds = (arm[0], not arm.endswith('_ns'))
            out[f'{arm}|K{K}'] = run_branch(tr, d, K, seed, a, ds)
            out[f'{arm}|K{K}']['t'] = time.time() - t1
    out['t_total'] = time.time() - t0
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'))
    return sp, seed, out['t_total']


if __name__ == '__main__':
    # timing run: python enc.py C1_folda 0
    sp, seed = sys.argv[1], int(sys.argv[2])
    arms = sys.argv[3].split(',') if len(sys.argv) > 3 else ['B', 'C', 'D', 'C_ns']
    print(job((sp, seed, arms)))
