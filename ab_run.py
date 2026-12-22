"""ab-gpu (register_ab_draft.md): speed-insensitive CNN + label-free CNN weight, development on pump + motor.

One job = (unit, seed, arm). unit = pump 100to50_* / 100to75_* or motor 2000to1000_* / 2000to3000_* (24 units);
seed 0-2; arm:
  base : PLcat exactly as cnn-enc (SpecEnc, WEAK_P augmentation, 3 rounds x 1000 weighted-SupCon steps)
  S    : base + random time stretch of every training window, factor U(0.9, 1.1)
  M    : base + class-conditional MMD between labelled source windows of known class c and the selected T_adapt windows
         with pseudo-label c (encoder output, L2-normalised, RBF sigma^2 in {0.25, 1, 4}), weight 1
  SM   : S + M
After training: representation x = x~ (hand), z = z~_CNN; r_alpha = L2([sqrt(1-a) x, sqrt(a) z]), a in ALPHAS.
v2's decision (CPU, from the data package) is kept; v2's unknown windows are regrouped (frozen regroup) in r_alpha.
Gate: alpha* = argmin_a shift_pl(a) (ties -> smaller a), shift_pl = mean over known c of
energy(labelled source c, T_adapt windows with v2 pseudo-label c) / rho_s(a)  -- no target labels.
Usage: python ab_run.py <data folder> <out folder> [--arms base,S,M,SM] [--units ...] [--seeds 0,1,2] [--steps N]
"""
import argparse, json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
import ab_frozen as AF                                          # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ARMS = {'base': (False, 0.0), 'S': (True, 0.0), 'M': (False, 1.0), 'SM': (True, 1.0)}
STRETCH = 0.10
SIG2 = (0.25, 1.0, 4.0)
DEV = torch.device('cpu')
_DATA = {}


# ------------------------------------------------------------------ data
def load_unit(folder, unit):
    ds = 'pump' if unit.startswith('100to') else 'motor'
    if ds not in _DATA:
        _DATA[ds] = dict(np.load(os.path.join(folder, f'ab_{ds}.npz')))
    Z = _DATA[ds]
    g = lambda k: Z[f'{unit}|{k}']
    P, W = Z['F'], Z['W']
    s, a, e = g('s'), g('a'), g('e')
    Xs, Xa, Xe = P[s], P[a], P[e]
    ms_, ss_ = Xs.mean(0), Xs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Xa.mean(0), Xa.std(0); sa_[sa_ == 0] = 1
    d = dict(Xs=(Xs - ms_) / ss_, Xa=(Xa - ma_) / sa_, Xe=(Xe - ma_) / sa_, ys=g('ys'), lab=g('lab'), ya=g('ya'),
             ye=g('ye'), known=[0, 1], unknown=[2, 3, 4])
    Wd = {k: AF.zn(W[i].astype(np.float32)) for k, i in (('s', s), ('a', a), ('e', e))}
    v2 = {sd: (g(f'final_v2_s{sd}'), g(f'pa_v2_s{sd}'), int(g(f'K_u_s{sd}'))) for sd in (0, 1, 2)}
    return ds, d, Wd, v2


# ------------------------------------------------------------------ encoder with augmentation
def time_stretch(x, r):
    """x (B, C, L); per window factor s ~ U(1 - r, 1 + r); y(t) = x(s t), circular, linear interpolation."""
    B, C, L = x.shape
    s = 1 - r + 2 * r * torch.rand(B, 1, device=x.device)
    pos = torch.arange(L, device=x.device, dtype=x.dtype)[None, :] * s
    i0 = torch.floor(pos).long()
    fr = (pos - i0)[:, None, :]
    i0 = (i0 % L)[:, None, :].expand(B, C, L)
    i1 = (i0 + 1) % L
    return x.gather(-1, i0) * (1 - fr) + x.gather(-1, i1) * fr


class AugEnc(nn.Module):
    """= cnn_arms.AugEnc (WEAK_P in train mode), optionally preceded by the time stretch."""
    def __init__(self, enc, stretch):
        super().__init__()
        self.enc, self.stretch = enc, stretch

    def forward(self, x):
        if self.training:
            if self.stretch:
                x = time_stretch(x, STRETCH)
            x = AF.vectorized_aug(x, AF.WEAK_P)
        return self.enc(x)


def new_enc(d, W, seed, stretch):
    torch.manual_seed(seed)
    mu, sd = AF.spec_stats(np.concatenate([W['s'][d['lab']], W['a']]))
    return AugEnc(AF.SpecEnc(W['s'].shape[1], mu, sd), stretch).to(DEV)


@torch.no_grad()
def embed(enc, X, bs=256):
    enc.eval()
    return torch.cat([enc(torch.as_tensor(X[i:i + bs]).to(DEV)).cpu() for i in range(0, len(X), bs)]).double().numpy()


def emb3(enc, W):
    return AF.ztilde(*[embed(enc, W[k]) for k in ('s', 'a', 'e')])


# ------------------------------------------------------------------ training round (= v41.train_round + device + MMD)
def mmd2(A, B):
    def k(X, Y):
        D = torch.cdist(X, Y) ** 2
        return sum(torch.exp(-D / (2 * s2)) for s2 in SIG2) / len(SIG2)
    return k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean()


def train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, lam):
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    curve = []
    for _ in range(AF.STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (AF.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:AF.N_TGT]]
        x = torch.cat([Xs_t[bs.to(Xs_t.device)], Xa_t[bt.to(Xa_t.device)]])
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        beta = torch.ones(len(y), len(y))
        h = enc(x)
        loss = AF.supcon(head(h).cpu(), yi, a, beta)          # frozen SupCon on CPU (small tensors; graph kept)
        if lam > 0:
            hn = F.normalize(h, dim=1)
            ns = len(bs)
            terms = []
            for c in d['known']:
                S = hn[:ns][(ys_t[bs] == c).to(h.device)]
                T = hn[ns:][(pa_t[bt] == c).to(h.device)]
                if len(S) >= 2 and len(T) >= 2:
                    terms.append(mmd2(S, T))
            if terms:
                loss = loss + lam * torch.stack(terms).mean().cpu()
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return curve


def train_plcat(d, W, seed, stretch, lam):
    """= cnn_arms.arm_pl(rep='cat') with the arm options; returns PLcat's own final eval and (X3, Z3)."""
    X3 = AF.deshift(d['Xs'], d['Xa'], d['Xe'])
    res0, _, info0 = AF.decide(*X3, d, seed, False)
    w0 = AF.confidence(X3[1], info0['cent'])
    enc = new_enc(d, W, seed, stretch)
    head = AF.proj_head().to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']).to(DEV), torch.as_tensor(W['a']).to(DEV)
    pa, w, S3 = info0['pa'], w0, X3
    curves = []
    for rnd in range(1, AF.ROUNDS + 1):
        sel = w >= np.median(w)
        nnl = AF.nearest_label(S3[0], S3[1], d, pa)
        curves.append(train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, lam)[-1])
        Z3 = emb3(enc, W)
        S3 = AF.concat(X3, Z3)
        res, _, info = AF.decide(*S3, d, seed, False)
        pa, w = info['pa'], AF.confidence(S3[1], info['cent'])
    return res['eval'], res0['eval'], X3, Z3, curves


# ------------------------------------------------------------------ gate
def r_alpha(X3, Z3, a):
    out = []
    for x, z in zip(X3, Z3):
        r = np.concatenate([np.sqrt(1 - a) * AF.norm(x), np.sqrt(a) * AF.norm(z)], 1)
        out.append(r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12))
    return out


def shift_pl(R, d, pa, seed, labels=None):
    rho, _ = AF.rho_source(R[0], d, seed)
    rng = np.random.default_rng(0)
    cap = lambda X: X[rng.choice(len(X), min(300, len(X)), replace=False)]
    y = pa if labels is None else labels
    return float(np.mean([AF.energy(cap(R[0][d['lab'] & (d['ys'] == k)]), cap(R[1][y == k])) for k in d['known']]) / rho)


def job(folder, out, unit, seed, arm):
    t0 = time.time()
    ds, d, W, v2 = load_unit(folder, unit)
    final, pa, K_u = v2[seed]
    stretch, lam = ARMS[arm]
    own, v1, X3, Z3, curves = train_plcat(d, W, seed, stretch, lam)
    o = dict(unit=unit, ds=ds, seed=seed, arm=arm, v1=v1, plcat_own=own, loss_end=curves, device=str(DEV),
             v2=AF.metrics(final, d['ye'], d['known'], d['unknown'], int(final.max()) - 99 if (final >= 100).any() else 0))
    al = {}
    for a in ALPHAS:
        R = r_alpha(X3, Z3, a)
        fA, n_unk, _ = AF.regroup(R, d, final, pa, K_u, seed, None, None, AF.KMeans)
        ev = AF.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        al[str(a)] = dict(clu=ev['acc_unknown_clu'], nmi=ev['nmi'], n_groups=n_unk, shift_pl=shift_pl(R, d, pa, seed),
                          shift_true=shift_pl(R, d, pa, seed, d['ya']), H=ev['H'])
    o['alpha'] = al
    star = min(ALPHAS, key=lambda a: (al[str(a)]['shift_pl'], a))
    o['alpha_star'] = star
    o['gated'] = al[str(star)]
    o['t'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(o, open(os.path.join(out, f'{unit}_s{seed}_{arm}.json'), 'w'), default=float)
    return o


def all_units():
    S = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
    return [f'{t}_{s}' for t in ('100to50', '100to75') for s in S] + \
           [f'2000to{t}_R{i}' for t in (1000, 3000) for i in range(6)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--arms', default='base,S,M,SM'); ap.add_argument('--units', default='')
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    A = ap.parse_args()
    if A.device == 'cuda' and not torch.cuda.is_available():
        sys.exit('STOP: CUDA not available')
    DEV = torch.device(A.device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    if A.steps:
        AF.STEPS = A.steps
    units = A.units.split(',') if A.units else all_units()
    todo = [(u, int(s), a) for a in A.arms.split(',') for s in A.seeds.split(',') for u in units]
    todo = [x for x in todo if not os.path.exists(os.path.join(A.out, f'{x[0]}_s{x[1]}_{x[2]}.json'))]
    print(f'device {DEV}  torch {torch.__version__}  jobs to run {len(todo)}', flush=True)
    t0 = time.time()
    for k, (u, s, a) in enumerate(todo, 1):
        o = job(A.data, A.out, u, s, a)
        el = time.time() - t0
        print(f'[{k}/{len(todo)}] {a} {u} seed {s}: {o["t"]:.0f}s  alpha* {o["alpha_star"]}  '
              f'(elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
    print('done', round((time.time() - t0) / 60, 1), 'min', flush=True)
