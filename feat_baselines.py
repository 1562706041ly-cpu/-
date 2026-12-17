"""cmp-feat (register_cmp_feat.md): baselines on the SAME input as methods v1 / v2 / v3.

Input of every baseline = method v1's x~ (log, per-domain standardisation, de-shift, L2; v33.deshift(v33.load(sp))),
multiplied by sqrt(d) so that each feature has unit scale for the networks (a constant factor; same information).
Deep baselines (OSBP, DANN + entropy threshold, DCC, OVANet): the frozen cmp75 code is imported read-only from
/projects/sandbox/cmp75/code; only these attributes are replaced at run time:
  SpecEnc(in_ch, mu, sd) -> FeatEnc: MLP d -> 256 -> 128 -> 64, ReLU between layers (= method v2's encoder v40.MLP)
  spec_stats             -> no statistics (FeatEnc does not use them)
  da_common.window_norm  -> identity (features are already standardised)
  vectorized_aug(x, P)   -> feat_aug(x, P): the same parameter dict in feature space:
                            x * (1 + U(-scale, scale)) per sample, + N(0, noise^2) per feature, then a random fraction
                            `mask` of features set to 0 ('shift' has no feature-space meaning and is ignored)
  Configurations, steps, losses, decision and k = 3 unknown-clustering rules: unchanged.
Traditional baselines (new, no deep training):
  MSP : FeatEnc + Linear(64, 2) trained with cross-entropy on the labelled source windows (Adam 1e-3, wd 1e-4,
        2000 steps, batch 32, class-balanced); reject if max softmax < 5th percentile of the labelled source windows.
  MAHA: class means of labelled source windows, shared covariance (Ledoit-Wolf); score = min Mahalanobis distance;
        reject if score > 95th percentile of the labelled source scores.
  Both: rejected T_adapt windows -> k-means k = 3 (da_common.kmeans_unknown), rejected T_eval -> nearest centre.
Every run returns the T_eval final labels in the cs_adapter convention and is scored with evaluate_cmp.evaluate_final.
"""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

os.environ.setdefault('PUMP_DEVICE', 'cpu')
sys.dont_write_bytecode = True
CODE = '/projects/sandbox/cmp75/code'
for p in (CODE, '/projects/sandbox/v33-cs', '/projects/sandbox/cmp-cs-v1/sandbox_tools', '/projects/sandbox/confirm75',
          '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import torch                                          # noqa: E402
import torch.nn as nn                                 # noqa: E402
import torch.nn.functional as F                       # noqa: E402
import v33                                            # noqa: E402
import evaluate_cmp as EV                             # noqa: E402
import da_common as DC                                # noqa: E402
import baselines_cmp2 as B2                           # noqa: E402
import baselines_da1 as BL                            # noqa: E402
import cs_adapter as CA                               # noqa: E402
from sklearn.covariance import LedoitWolf             # noqa: E402

UNK = 100


class FeatEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x):
        return self.f(x)


_D = {'d': None}


def feat_aug(x, P):
    B, D = x.shape
    s = P.get('scale', 0.0)
    out = x * (1 + (torch.rand(B, 1, device=x.device) * 2 - 1) * s) if s else x
    if P.get('noise', 0.0):
        out = out + P['noise'] * torch.randn_like(out)
    m = P.get('mask', 0.0)
    if m:
        nz = int(round(m * D))
        idx = torch.rand(B, D, device=x.device).argsort(1)[:, :nz]
        keep = torch.ones(B, D, device=x.device)
        keep.scatter_(1, idx, 0.0)
        out = out * keep
    return out


def patch():
    B2.SpecEnc = lambda in_ch, mu, sd: FeatEnc(_D['d'])
    B2.spec_stats = lambda X: (None, None)
    B2.vectorized_aug = feat_aug
    BL.vectorized_aug = feat_aug
    BL._make_encoder = lambda P: FeatEnc(P.X_all.shape[1]).to(B2.DEVICE)
    DC.window_norm = lambda X: np.asarray(X, np.float32)
    B2.N_CH = None


# ------------------------------------------------------------------ data: x~ * sqrt(d), cs-like object
def load_cs(sp, task):
    if task == '75':
        import run75
        d = run75.load75(sp)
        s = np.load(f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz')
    else:
        d = v33.load(sp)
        s = np.load(f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz')
    Xs, Xa, Xe = (np.asarray(a, np.float32) * np.float32(np.sqrt(d['Xs'].shape[1])) for a in v33.deshift(d['Xs'], d['Xa'], d['Xe']))
    ms = s['meta_src']
    assert len(ms) == len(Xs) and np.array_equal(np.asarray(s['lab_src'], bool), np.asarray(d['lab'], bool))
    part = np.asarray(s['part_tgt'])
    cs = SimpleNamespace(name=f'{task}_{sp}', known=[0, 1], unknown=[2, 3, 4], X_src=Xs, y_src=np.asarray(d['ys'], np.int64),
                         lab_src=np.asarray(d['lab'], bool), lab_idx=np.where(d['lab'])[0].astype(int), meta_src=ms,
                         X_adapt=Xa, y_adapt=np.asarray(d['ya'], np.int64), X_eval=Xe, y_eval=np.asarray(d['ye'], np.int64),
                         pool_src=np.asarray(ms['pool_index'], np.int64),
                         pool_adapt=np.asarray(s['meta_tgt']['pool_index'], np.int64)[part == 0])
    _D['d'] = Xs.shape[1]
    return cs


# ------------------------------------------------------------------ deep baselines (frozen code, patched input)
def run_deep(method, cs, seed, smoke=0):
    if method == 'ovanet':                                    # = cmp_run2.run_ovanet (labelled set = lab_src)
        orig = DC.balanced_labels
        DC.balanced_labels = lambda rng, known, G, Rk, y_src: (orig(rng, known, G, Rk, y_src), np.asarray(cs.lab_idx, int))[1]
        try:
            bundle = CA.ovanet_bundle(cs)
            cfg = BL.BaseConfig.smoke('ovanet', smoke) if smoke else BL.BaseConfig(method='ovanet', steps=1500, warmup=0)
            res, art = BL.run_ovanet(bundle, cfg, seed, lambda m: None)
        finally:
            DC.balanced_labels = orig
        assert res['labeled_idx'] == cs.lab_idx.tolist()
        raw = np.asarray(art['raw_eval']['rule_kmeans'], np.int64)
        return CA.raw_to_final(raw, 2, cs.known), 3, res['da_v2']['rule_kmeans']['info']['status']
    cfg = {'osbp': B2.OsbpConfig, 'dann': B2.DannConfig, 'dcc': B2.DccConfig}[method]()
    if smoke:
        if method == 'dcc':
            cfg.warmup_steps, cfg.stage_size, cfg.stop_steps = max(2, smoke // 2), max(1, smoke // 4), smoke
        else:
            cfg.steps = smoke
    fn = {'osbp': B2.run_osbp, 'dann': B2.run_dann, 'dcc': B2.run_dcc}[method]
    final, n_unk, status, _, _ = fn(cs, seed, cfg, lambda m: None)
    return final, n_unk, status


# ------------------------------------------------------------------ traditional baselines
def _k3(Fa, rej_a, Fe, rej_e, pred_known, seed):
    final = np.asarray(pred_known, np.int64).copy()
    lab_k, info = DC.kmeans_unknown(Fa[rej_a], Fe[rej_e], k=3, seed=seed)
    final[rej_e] = UNK + lab_k
    return final, 3, info['status']


def run_msp(cs, seed, smoke=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 10000)
    XL = torch.as_tensor(cs.X_src[cs.lab_idx]); YL = torch.as_tensor(cs.y_src[cs.lab_idx])
    ci = [torch.where(YL == c)[0] for c in (0, 1)]
    enc, head = FeatEnc(XL.shape[1]), nn.Linear(64, 2)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    for _ in range(smoke or 2000):
        b = torch.cat([ix[torch.randint(len(ix), (16,), generator=g)] for ix in ci])
        loss = F.cross_entropy(head(enc(XL[b])), YL[b])
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        def sc(X):
            z = enc(torch.as_tensor(X)); p = F.softmax(head(z), 1)
            return z.double().numpy(), p.max(1).values.double().numpy(), p.argmax(1).numpy()
        _, sl, _ = sc(cs.X_src[cs.lab_idx]); za, sa, _ = sc(cs.X_adapt); ze, se, pe = sc(cs.X_eval)
    t = np.percentile(sl, 5)
    return _k3(za, sa < t, ze, se < t, pe, seed)


def run_maha(cs, seed, smoke=0):
    XL, YL = cs.X_src[cs.lab_idx].astype(np.float64), cs.y_src[cs.lab_idx]
    mu = np.stack([XL[YL == c].mean(0) for c in (0, 1)])
    P = LedoitWolf().fit(np.concatenate([XL[YL == c] - mu[c] for c in (0, 1)])).precision_

    def sc(X):
        X = X.astype(np.float64)
        d = np.stack([np.einsum('ij,jk,ik->i', X - m, P, X - m) for m in mu], 1)
        return d.min(1), d.argmin(1)
    sl, _ = sc(XL); sa, _ = sc(cs.X_adapt); se, pe = sc(cs.X_eval)
    t = np.percentile(sl, 95)
    return _k3(cs.X_adapt, sa > t, cs.X_eval, se > t, pe, seed)


METHODS = ('osbp', 'dann', 'dcc', 'ovanet', 'msp', 'maha')


def run_one(method, sp, task, seed, smoke=0):
    patch()
    torch.set_num_threads(1)
    cs = load_cs(sp, task)
    t0 = time.time()
    if method in ('msp', 'maha'):
        final, n_unk, status = (run_msp if method == 'msp' else run_maha)(cs, seed, smoke)
    else:
        final, n_unk, status = run_deep(method, cs, seed, smoke)
    ev = EV.evaluate_final(final, cs.y_eval, cs.known, cs.unknown, int(n_unk), str(status))
    return dict(method=method, split=sp, task=task, seed=seed, smoke=smoke, seconds=time.time() - t0,
                n_unknown_cat=int(n_unk), clu_status=str(status), **{k: float(ev[k]) for k in EV.METRICS})
