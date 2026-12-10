"""v40-cs: design v4.0 (design-v3/addendum_v4_0.md, sha256 2d60c128...). One job = (split, seed).

Arms: P1 (feature-space SimCLR MLP), P1cat ([x~, z~_P1]), P2 (signal-space SimCLR, E0 spec encoder), P2cat ([x~, z~_P2]),
plus V1REPRO = method v1 on its own input x~ (must equal v34-cs/runs K10.OT.eval exactly).

Read-only reuse (nothing in these directories is written; no bytecode):
  v34-cs/v34.py      rho_source, subsamples, match_OT, merge_unknown, evaluate_g, cluster_decision_acc
  v33-cs/v33.py      load (method v1 input x, labels), norm, deshift, energy_matrix, nearest, comp
  feat-cs-v1         baseline.py / common.py via v33.load (LOGSET, kept, F_all; SPLITS, assert_allowed)
  cmp-cs-v1/sandbox_tools/evaluate_cmp.py   evaluate_final (common evaluator), boot / compare (in summarize.py)
  cmp-cs-v1/code/gpu_runtime.py             vectorized_aug (imported)
  cmp-cs-v1/code/m2_paderborn_kr_cmp.py     block, log_spectrum, SpecEnc: source extracted with ast and exec'ed
                                            verbatim (the module itself parses argv and loads data at import)
Pretraining functions receive only input arrays (no label array is passed to or read by them).
See decisions_prerun.md for every implementation choice.
"""
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v34-cs')
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/code')
import v34                                                    # noqa: E402
import v33                                                    # noqa: E402
import evaluate_cmp as EV                                     # noqa: E402
import torch                                                  # noqa: E402
import torch.nn as nn                                         # noqa: E402
import torch.nn.functional as F                               # noqa: E402
os.environ.setdefault('PUMP_DEVICE', 'cpu')
from gpu_runtime import vectorized_aug                        # noqa: E402
from sklearn.cluster import KMeans                            # noqa: E402
from sklearn.metrics import roc_auc_score                     # noqa: E402

OUT = '/projects/sandbox/v40-cs'
SPL = EV.SPL
SEEDS = (0, 1, 2)
K = 10
M2 = '/projects/sandbox/cmp-cs-v1/code/m2_paderborn_kr_cmp.py'
GPUR = '/projects/sandbox/cmp-cs-v1/code/gpu_runtime.py'

# ------------------------------------------------------------------ E0 spec encoder, extracted verbatim
_src = open(M2).read()
_SEG = {}
for _n in ast.parse(_src).body:
    if isinstance(_n, (ast.FunctionDef, ast.ClassDef)) and _n.name in ('block', 'log_spectrum', 'SpecEnc'):
        _SEG[_n.name] = ast.get_source_segment(_src, _n)
assert set(_SEG) == {'block', 'log_spectrum', 'SpecEnc'}
_NS = dict(torch=torch, nn=nn)
exec('\n\n'.join(_SEG[k] for k in ('block', 'log_spectrum', 'SpecEnc')), _NS)
block, log_spectrum, SpecEnc = _NS['block'], _NS['log_spectrum'], _NS['SpecEnc']
E0_STRONG_P = dict(shift=256, scale=0.2, noise=0.1, mask=0.10)      # = m2 line 983 'p' (and sup_aug)


def zn(X):
    """= m2 --norm window: per-window, per-channel z-score (copied verbatim from the lambda)."""
    return ((X - X.mean(-1, keepdims=True)) / np.maximum(X.std(-1, keepdims=True), 1e-8)).astype(np.float32)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ SimCLR pieces
def nt_xent(h, tau):
    """h: (2n, d), rows i and i+n are the two views of sample i. Standard NT-Xent (SimCLR), mean over 2n anchors."""
    z = F.normalize(h, dim=1)
    n = z.shape[0] // 2
    sim = (z @ z.t()) / tau
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool), float('-inf'))
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, tgt)


def proj_head():
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))


class MLP(nn.Module):
    def __init__(s, d_in=222):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(s, x):
        return s.f(x)


def feat_aug(x, noise=0.1, frac=0.2):
    """Per view: x + N(0, 0.1^2) on every feature, then exactly round(0.2 * d) features per sample set to 0."""
    B, D = x.shape
    out = x + noise * torch.randn_like(x)
    nz = int(round(frac * D))
    idx = torch.rand(B, D).argsort(1)[:, :nz]
    keep = torch.ones(B, D)
    keep.scatter_(1, idx, 0.0)
    return out * keep


def train_simclr(enc, head, pool, aug, bs, steps, log_every=1):
    """pool: torch tensor of input windows/features (no labels). Uniform batches without replacement within a batch."""
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    curve = []
    N = len(pool)
    for step in range(steps):
        enc.train(); head.train()
        b = torch.randperm(N)[:bs]
        x = pool[b]
        v = torch.cat([aug(x), aug(x)])
        loss = nt_xent(head(enc(v)), 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return curve


@torch.no_grad()
def embed(enc, X, bs=256):
    enc.eval()
    return torch.cat([enc(torch.as_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).double().numpy()


def pretrain_P1(Xpool, seed, steps=1000):
    """Xpool: (N, 222) float array = [all source windows; T_adapt] of method v1's standardised input. No labels."""
    torch.manual_seed(seed)
    enc, head = MLP(Xpool.shape[1]), proj_head()
    pool = torch.as_tensor(np.asarray(Xpool, np.float32))
    curve = train_simclr(enc, head, pool, feat_aug, 256, steps)
    return enc, curve


def spec_stats(Wpool):
    """= m2 lines 422-426: per-channel, per-bin log-spectrum mean / std (>= 1e-3) of the pretraining windows."""
    with torch.no_grad():
        S = torch.cat([log_spectrum(torch.as_tensor(Wpool[i:i + 512])) for i in range(0, len(Wpool), 512)])
    return S.mean(0, keepdim=True).numpy(), np.maximum(S.std(0, keepdim=True).numpy(), 1e-3)


def pretrain_P2(Wpool, seed, steps=1500):
    """Wpool: (N, 4, 2048) z-scored windows = [all source windows; T_adapt]. No labels."""
    torch.manual_seed(seed)
    mu, sd = spec_stats(Wpool)
    enc, head = SpecEnc(Wpool.shape[1], mu, sd), proj_head()
    pool = torch.as_tensor(Wpool)
    curve = train_simclr(enc, head, pool, lambda x: vectorized_aug(x, E0_STRONG_P), 128, steps)
    return enc, curve


# ------------------------------------------------------------------ section 4: z -> z~ ; concatenation
def domain_std(Zs, Za, Ze):
    ms, ss = Zs.mean(0), Zs.std(0); ss[ss == 0] = 1
    ma, sa = Za.mean(0), Za.std(0); sa[sa == 0] = 1
    return (Zs - ms) / ss, (Za - ma) / sa, (Ze - ma) / sa


def ztilde(Zs, Za, Ze):
    return v33.deshift(*domain_std(Zs, Za, Ze))


def concat(X3, Z3):
    return tuple(v33.norm(np.concatenate([v33.norm(a), v33.norm(b)], 1)) for a, b in zip(X3, Z3))


# ------------------------------------------------------------------ method v1 decision pipeline (= v1_export.ot_k10)
def method_v1(Ss, Sa, Se, d, seed):
    known, unknown, ya = d['known'], d['unknown'], d['ya']
    rho, rho_detail = v34.rho_source(Ss, d, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = v33.energy_matrix(Sa, la, K, P, seed)
    sub = v34.subsamples(Sa, la, K, seed)
    pe = v33.nearest(Se, cent)
    ot, otinfo = v34.match_OT(E, True)
    g, D = v34.merge_unknown([q for q in range(K) if q not in ot], sub, rho)
    ev = v34.evaluate_g(pe, d['ye'], ot, g, known, unknown)
    final = np.array([known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in pe], np.int64)
    n_unk = len(set(g.values()))
    evc = EV.evaluate_final(final, d['ye'], known, unknown, n_unk)        # common cmp_v1 evaluator
    assert all(evc[m] == ev[m] for m in EV.METRICS), (evc, ev)
    # diagnostics (T_adapt labels; not used by any decision)
    cnt = np.array(v33.comp(la, ya, K))
    purity = float(cnt.max(1).sum() / len(ya))
    e = E.min(1)
    is_unk = np.array([int(cnt[q].argmax()) not in known for q in range(K)])
    auroc = float(roc_auc_score(is_unk, e)) if 0 < is_unk.sum() < K else float('nan')
    cosd = {}
    for i, c in enumerate(known):
        ps = P[i].mean(0)
        for j, c2 in enumerate(known):
            pt = Sa[ya == c2].mean(0)
            cosd[f'src{c}_tgt{c2}'] = float(ps @ pt / (np.linalg.norm(ps) * np.linalg.norm(pt) + 1e-12))
    diag = dict(purity=purity, auroc_e=auroc, n_unknown_major_clusters=int(is_unk.sum()),
                cos_same=float(np.mean([cosd[f'src{c}_tgt{c}'] for c in known])),
                cos_cross=float(np.mean([cosd[f'src{a}_tgt{b}'] for a in known for b in known if a != b])),
                cos=cosd, cdec=v34.cluster_decision_acc(cnt.tolist(), ot, known),
                rho_s=rho, rho_detail=rho_detail, e=e.tolist(), composition=cnt.tolist(),
                vmap={str(q): v for q, v in ot.items()}, group={str(q): v for q, v in g.items()},
                otsu_exp_t=otinfo['exp_t'], ot_log=otinfo['log'], n_unknown_cat=n_unk)
    return dict(eval={m: ev[m] for m in ev}, diag=diag), final


# ------------------------------------------------------------------ data
def load(sp):
    d = v33.load(sp)                                  # method v1 input and labels (unchanged)
    s = np.load(v33_assert(f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz'))
    part = np.asarray(s['part_tgt'])                  # T_adapt / T_eval partition, not a label
    Ws = zn(np.asarray(s['X_src'], np.float32))
    Wt = np.asarray(s['X_tgt'], np.float32)
    W = dict(s=Ws, a=zn(Wt[part == 0]), e=zn(Wt[part == 1]))
    assert len(W['s']) == len(d['Xs']) and len(W['a']) == len(d['Xa']) and len(W['e']) == len(d['Xe'])
    return d, W


def v33_assert(p):
    from common import assert_allowed                  # feat-cs-v1/common.py (path added by v33)
    return assert_allowed(p)


def run_arms(d, W, seed, arms=('V1REPRO', 'P1', 'P1cat', 'P2', 'P2cat'), steps1=1000, steps2=1500):
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])       # method v1's x~
    out, preds, emb = {}, {}, {}
    t = {}
    if 'V1REPRO' in arms:
        t0 = time.time()
        out['V1REPRO'], preds['V1REPRO'] = method_v1(*X3, d, seed)
        t['V1REPRO'] = time.time() - t0
    if any(a.startswith('P1') for a in arms):
        t0 = time.time()
        enc, curve = pretrain_P1(np.concatenate([d['Xs'], d['Xa']]), seed, steps1)
        Z = [embed(enc, np.asarray(x, np.float32)) for x in (d['Xs'], d['Xa'], d['Xe'])]
        t['P1_pretrain'] = time.time() - t0
        Z3 = ztilde(*Z)
        emb['P1'] = Z
        out['P1_loss'] = curve
        for a, S3 in (('P1', Z3), ('P1cat', concat(X3, Z3))):
            if a in arms:
                out[a], preds[a] = method_v1(*S3, d, seed)
    if any(a.startswith('P2') for a in arms):
        t0 = time.time()
        enc, curve = pretrain_P2(np.concatenate([W['s'], W['a']]), seed, steps2)
        Z = [embed(enc, W[k]) for k in ('s', 'a', 'e')]
        t['P2_pretrain'] = time.time() - t0
        Z3 = ztilde(*Z)
        emb['P2'] = Z
        out['P2_loss'] = curve
        for a, S3 in (('P2', Z3), ('P2cat', concat(X3, Z3))):
            if a in arms:
                out[a], preds[a] = method_v1(*S3, d, seed)
    out['t'] = t
    return out, preds, emb


def job(args):
    sp, seed, nthr = args
    torch.set_num_threads(nthr)
    t0 = time.time()
    d, W = load(sp)
    out, preds, emb = run_arms(d, W, seed)
    out.update(split=sp, seed=seed, t_total=time.time() - t0, torch_threads=nthr,
               n=dict(source=len(d['Xs']), adapt=len(d['Xa']), eval=len(d['Xe'])))
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'))
    np.savez_compressed(f'{OUT}/runs/{sp}_s{seed}_preds.npz', **{f'final_{a}': p for a, p in preds.items()},
                        **{f'z{a}_{k}': z.astype(np.float32) for a, Z in emb.items() for k, z in zip('sae', Z)})
    return sp, seed, out['t_total'], out['t']


if __name__ == '__main__':
    import multiprocessing as mp
    nproc, nthr = int(sys.argv[1]), int(sys.argv[2])
    todo = [(sp, s, nthr) for sp in SPL for s in SEEDS]
    if len(sys.argv) > 3:                       # job slice "a:b" (the sandbox shell cannot keep a detached process)
        a, b = (int(v) for v in sys.argv[3].split(':'))
        todo = todo[a:b]
    todo = [t for t in todo if not os.path.exists(f'{OUT}/runs/{t[0]}_s{t[1]}.json')]
    t0 = time.time()
    print('start UTC', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'procs', nproc, 'threads', nthr, flush=True)
    with mp.get_context('spawn').Pool(nproc) as pool:
        for sp, s, tt, t in pool.imap_unordered(job, todo):
            print(f'{sp} seed {s} done in {tt:.0f}s {json.dumps({k: round(v, 1) for k, v in t.items()})} '
                  f'(wall {time.time() - t0:.0f}s)', flush=True)
    print('end UTC', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'wall', round(time.time() - t0), 's', flush=True)
