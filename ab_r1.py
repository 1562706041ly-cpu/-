"""r1 (register_r1.md): round 1 of loss / architecture changes for the CNN of 'hand decision + CNN grouping + gate'.
The frozen ab_run.py / ab_frozen.py (code-ab-gpu) are imported unchanged; gate, regrouping, v2 decision and evaluation
are theirs. Only the CNN training differs between arms:
  base : ab_run.train_plcat (unchanged; run here only for the gearbox M level, other datasets reuse earlier runs)
  P    : physics-prior input. Encoder input = [log spectrum of x, log spectrum of the envelope of x] (2C channels):
         envelope = |analytic signal| of x with the lowest 1/16 of the band removed (high-pass), mean removed;
         same conv stack as SpecEnc (in_ch = 2C), per channel / bin standardisation with pool statistics.
  D    : domain-specific BatchNorm. Two copies of SpecEnc that share every weight (conv and BN affine) but keep
         separate BN statistics: source windows go through the source copy, T_adapt / T_eval through the target copy.
  X    : cross-domain positives. Weighted SupCon as v2, but for anchors with a KNOWN label only windows of the OTHER
         domain with the same label are positives (source c <-> target pseudo-label c); unknown pseudo-labels keep
         their positives. (The original SupCon already counts both same- and cross-domain pairs as positives.)
Usage: python ab_r1.py <data folder> <out folder> [--arms P,D,X,base] [--device cuda] [--steps N]"""
import argparse, copy, json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
import ab_run as R                                              # noqa: E402  (frozen)
import ab_frozen as AF                                          # noqa: E402  (frozen)

PREFIX = (('100to', 'pump'), ('2000to', 'motor'), ('g3000to', 'gearm'), ('h40to', 'hust'))


def ds_of(unit):
    return next(k for p, k in PREFIX if unit.startswith(p))


def load_unit(folder, unit):
    """= ab_run.load_unit with the dataset key taken from the unit prefix."""
    ds = ds_of(unit)
    if ds not in R._DATA:
        R._DATA[ds] = dict(np.load(os.path.join(folder, f'ab_{ds}.npz')))
    Z = R._DATA[ds]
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


# ------------------------------------------------------------------ P
def envelope(x):
    L = x.shape[-1]
    h = torch.zeros(L, device=x.device, dtype=x.dtype)
    h[L // 16:L // 2] = 2.0
    env = torch.fft.ifft(torch.fft.fft(x, dim=-1) * h, dim=-1).abs()
    return env - env.mean(-1, keepdim=True)


def p_spec(x):
    return torch.cat([AF.log_spectrum(x), AF.log_spectrum(envelope(x))], 1)


class PEnc(nn.Module):
    def __init__(s, in_ch, mu, sd):
        super().__init__()
        s.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32)); s.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
        s.f = nn.Sequential(AF.block(2 * in_ch, 32, 15, 2), AF.block(32, 64, 5), AF.block(64, 64, 3), AF.block(64, 64, 3),
                            nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(s, x):
        return s.f((p_spec(x) - s.mu) / s.sd)


def p_stats(Wpool):
    with torch.no_grad():
        S = torch.cat([p_spec(torch.as_tensor(Wpool[i:i + 512])) for i in range(0, len(Wpool), 512)])
    return S.mean(0, keepdim=True).numpy(), np.maximum(S.std(0, keepdim=True).numpy(), 1e-3)


# ------------------------------------------------------------------ D
def tie(src, dst):
    for ms, mt in zip(src.modules(), dst.modules()):
        if isinstance(ms, (nn.Conv1d, nn.BatchNorm1d)):
            mt.weight = ms.weight
            mt.bias = ms.bias


# ------------------------------------------------------------------ X
def supcon_x(h, y, a, dom, kn):
    """= ab_frozen.supcon with beta = 1, positives restricted to the other domain for known labels."""
    z = F.normalize(h, dim=1)
    s = z @ z.t() / AF.TAU
    n = len(y)
    eye = torch.eye(n, dtype=torch.bool)
    same = (y[:, None] == y[None, :]) & ~eye
    isk = torch.isin(y, kn)
    pos = same & ((dom[:, None] != dom[None, :]) | ~isk[:, None])
    lg = s.masked_fill(eye, float('-inf'))
    logp = s - torch.logsumexp(lg, 1, keepdim=True)
    npos = pos.sum(1)
    valid = npos > 0
    mpos = (logp * pos).sum(1)[valid] / npos[valid]
    av = a[valid]
    return -(av * mpos).sum() / av.sum()


# ------------------------------------------------------------------ training (= ab_run.train_round / train_plcat + arms)
def train_round(enc, enc_t, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, xpos):
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    kn = torch.as_tensor([lmap[c] for c in d['known']])
    curve = []
    for _ in range(AF.STEPS):
        enc.train(); head.train()
        if enc_t is not None:
            enc_t.train()
        bs = torch.cat([ix[torch.randint(len(ix), (AF.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:AF.N_TGT]]
        xs, xt = Xs_t[bs.to(Xs_t.device)], Xa_t[bt.to(Xa_t.device)]
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        dom = torch.cat([torch.zeros(len(bs), dtype=torch.long), torch.ones(len(bt), dtype=torch.long)])
        h = enc(torch.cat([xs, xt])) if enc_t is None else torch.cat([enc(xs), enc_t(xt)])
        z = head(h).cpu()
        loss = supcon_x(z, yi, a, dom, kn) if xpos else AF.supcon(z, yi, a, torch.ones(len(y), len(y)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return curve


def train_arm(d, W, seed, arm):
    X3 = AF.deshift(d['Xs'], d['Xa'], d['Xe'])
    res0, _, info0 = AF.decide(*X3, d, seed, False)
    w0 = AF.confidence(X3[1], info0['cent'])
    torch.manual_seed(seed)
    pool = np.concatenate([W['s'][d['lab']], W['a']])
    if arm == 'P':
        mu, sd = p_stats(pool)
        enc = R.AugEnc(PEnc(W['s'].shape[1], mu, sd), False).to(R.DEV)
    else:
        mu, sd = AF.spec_stats(pool)
        enc = R.AugEnc(AF.SpecEnc(W['s'].shape[1], mu, sd), False).to(R.DEV)
    enc_t = None
    if arm == 'D':
        enc_t = copy.deepcopy(enc)
        tie(enc, enc_t)
    head = AF.proj_head().to(R.DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']).to(R.DEV), torch.as_tensor(W['a']).to(R.DEV)
    pa, w, S3 = info0['pa'], w0, X3
    curves = []
    for rnd in range(1, AF.ROUNDS + 1):
        sel = w >= np.median(w)
        nnl = AF.nearest_label(S3[0], S3[1], d, pa)
        curves.append(train_round(enc, enc_t, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, arm == 'X')[-1])
        et = enc if enc_t is None else enc_t
        Z3 = AF.ztilde(R.embed(enc, W['s']), R.embed(et, W['a']), R.embed(et, W['e']))
        S3 = AF.concat(X3, Z3)
        res, _, info = AF.decide(*S3, d, seed, False)
        pa, w = info['pa'], AF.confidence(S3[1], info['cent'])
    return res['eval'], res0['eval'], X3, Z3, curves


def job(folder, out, unit, seed, arm):
    """= ab_run.job with load_unit / train_arm of this file."""
    t0 = time.time()
    ds, d, W, v2 = load_unit(folder, unit)
    final, pa, K_u = v2[seed]
    if arm == 'base':
        own, v1, X3, Z3, curves = R.train_plcat(d, W, seed, False, 0.0)
    else:
        own, v1, X3, Z3, curves = train_arm(d, W, seed, arm)
    o = dict(unit=unit, ds=ds, seed=seed, arm=arm, v1=v1, plcat_own=own, loss_end=curves, device=str(R.DEV),
             v2=AF.metrics(final, d['ye'], d['known'], d['unknown'], int(final.max()) - 99 if (final >= 100).any() else 0))
    al = {}
    for a in R.ALPHAS:
        Rr = R.r_alpha(X3, Z3, a)
        fA, n_unk, _ = AF.regroup(Rr, d, final, pa, K_u, seed, None, None, AF.KMeans)
        ev = AF.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        al[str(a)] = dict(clu=ev['acc_unknown_clu'], nmi=ev['nmi'], n_groups=n_unk, shift_pl=R.shift_pl(Rr, d, pa, seed),
                          shift_true=R.shift_pl(Rr, d, pa, seed, d['ya']), H=ev['H'])
    o['alpha'] = al
    star = min(R.ALPHAS, key=lambda a: (al[str(a)]['shift_pl'], a))
    o['alpha_star'], o['gated'], o['t'] = star, al[str(star)], time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(o, open(os.path.join(out, f'{unit}_s{seed}_{arm}.json'), 'w'), default=float)
    return o


def all_jobs():
    S = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
    U = [f'{t}_{s}' for t in ('100to50', '100to75') for s in S] + [f'2000to{t}_R{i}' for t in (1000, 3000) for i in range(6)] + \
        [f'g3000to{t}_G{i}' for t in (1000, 2000) for i in range(6)] + [f'h40to{t}_T{i}' for t in (20, 70) for i in range(6)]
    jobs = [(u, s, a) for a in ('P', 'D', 'X') for s in (0, 1, 2) for u in U]
    jobs += [(u, s, 'base') for s in (0, 1, 2) for u in U if u.startswith('g3000to')]
    return jobs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--arms', default='P,D,X,base'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=0); ap.add_argument('--units', default='')
    A = ap.parse_args()
    if A.device == 'cuda' and not torch.cuda.is_available():
        sys.exit('STOP: CUDA not available')
    R.DEV = torch.device(A.device)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    if A.steps:
        AF.STEPS = A.steps
    arms = A.arms.split(',')
    todo = [j for j in all_jobs() if j[2] in arms and (not A.units or j[0] in A.units.split(','))]
    todo = [j for j in todo if not os.path.exists(os.path.join(A.out, f'{j[0]}_s{j[1]}_{j[2]}.json'))]
    print(f'device {R.DEV}  jobs to run {len(todo)} (of {len(all_jobs())})', flush=True)
    t0 = time.time()
    for k, (u, s, a) in enumerate(todo, 1):
        o = job(A.data, A.out, u, s, a)
        el = time.time() - t0
        print(f'[{k}/{len(todo)}] {a} {u} seed {s}: {o["t"]:.0f}s  alpha* {o["alpha_star"]}  '
              f'(elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
    print('done', round((time.time() - t0) / 60, 1), 'min', flush=True)
