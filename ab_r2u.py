"""r2u (register_r2u.md): arm X + U. Everything of arm X (ab_r1.train_arm / train_round, frozen) is reproduced line by
line; the only addition is the U branch inside every training step:
  pseudo-structure (fixed, before training): v2's unknown T_adapt windows (package pa_v2 >= 100) and K_u, grouped in the
    PURE hand representation X3 (= r_alpha with alpha 0) by the frozen regroup rule (k-means K_u + rho_s merge);
    confidence w = 1 - d1 / d2 to the group centres (d2 == 0 -> low), high = w >= median(w) AND nearest centre == own group;
    positive edges = high & same group & mutual k-NN in X3 (k = min(10, |U| - 1), self excluded), undirected, unique;
    group distance D_gh = energy(groups, <= 300 each, default_rng(seed)) / rho_s (X3 space).
  per step: 32 positive edges drawn group-balanced with replacement (numpy default_rng([seed, 31])), duplicates removed,
    windows = their endpoints (<= 64); no edge at all -> 64 high-confidence windows group-balanced (negatives only);
    negatives = pairs of these windows with different groups and D_gh > 2.
  L_U = mean_{P_b} d^2 + mean_{N_b} relu(m - d)^2 (empty term = 0; fewer than 2 groups -> branch skipped),
    d = euclidean distance of L2-normalised encoder outputs; m (per round) = median distance between labelled source
    windows of the two known classes, encoder in eval mode, no augmentation, no grad.
  isolation: the U forward runs with every BatchNorm momentum = 0 (running statistics unchanged; batch statistics still
    used, gradients kept) and inside torch.random.fork_rng with its own RNG state (augmentation of the U windows does not
    consume the X stream). With lam = 0 the branch still runs and the result must equal arm X exactly (smoke check).
Outputs per job: json (as r2a + U logs + ARI diagnostics), npz (CNN features Z3 float16, T_eval finals per alpha, hand
groups). Usage: python ab_r2u.py <data> <out> [--device cuda] [--steps N] [--lam 1.0] [--units ...]"""
import argparse, json, os, sys, time
from contextlib import contextmanager
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
import ab_r1 as Q                                               # noqa: E402  (r1, unchanged)
import ab_r2a as A2                                             # noqa: E402  (r2a, unchanged: groups_ta, indices)
import ab_run as R                                              # noqa: E402  (frozen)
import ab_frozen as AF                                          # noqa: E402  (frozen)
from sklearn.neighbors import NearestNeighbors                  # noqa: E402
from sklearn.metrics import adjusted_rand_score                 # noqa: E402

N_EDGES, N_FALLBACK, KNN, D_NEG = 32, 64, 10, 2.0
LAM = 30.0                      # fixed (register_r2u.md: from loss magnitudes only, no search)
GRAD_STEPS = (0, 99, 499, 999)  # steps of each round at which R_grad is recorded (diagnostic only)


# ------------------------------------------------------------------ pseudo-structure (hand space X3, fixed)
def structure(X3, d, pa_v2, K_u, seed):
    Ua, gl, rho = A2.groups_ta(X3, d, pa_v2, K_u, seed)
    S = dict(Ua=Ua, g=gl, ok=False, n_U=int(len(Ua)))
    G = sorted(set(gl.tolist())) if len(gl) else []
    S['n_groups'] = len(G)
    if len(G) < 2 or rho is None:
        return S
    Xu = X3[1][Ua]
    C = np.stack([Xu[gl == g].mean(0) for g in G])
    D = np.linalg.norm(Xu[:, None, :] - C[None], axis=2)
    o = np.argsort(D, 1)
    d1, d2 = D[np.arange(len(Xu)), o[:, 0]], D[np.arange(len(Xu)), o[:, 1]]
    w = np.where(d2 > 0, 1.0 - d1 / np.maximum(d2, 1e-300), 0.0)
    high = (w >= np.median(w)) & (np.array(G)[o[:, 0]] == gl)
    k = min(KNN, len(Xu) - 1)
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Xu).kneighbors(Xu, return_distance=False)[:, 1:]
    nbs = [set(r.tolist()) for r in nb]
    edges = sorted({(i, j) for i in range(len(Xu)) if high[i] for j in nbs[i]
                    if i < j and high[j] and gl[i] == gl[j] and i in nbs[j]})
    rng = np.random.default_rng(seed)
    cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
    P = {g: cap(Xu[gl == g]) for g in G}
    Dg = {(a, b): AF.energy(P[a], P[b]) / rho for a in G for b in G if a < b}
    S.update(ok=True, high=high, edges=np.array(edges, int).reshape(-1, 2), Dg=Dg, rho=float(rho), w=w,
             n_high=int(high.sum()), n_edges=len(edges),
             edge_cover=float(len({x for e in edges for x in e}) / max(int(high.sum()), 1)))
    return S


def far(S, a, b):
    return a != b and S['Dg'][(min(a, b), max(a, b))] > D_NEG


def draw(S, rng):
    """positions in Ua of this step's windows, positive edges (local positions), negative pairs (local positions)."""
    g = S['g']
    if S['n_edges']:
        eg = g[S['edges'][:, 0]]
        groups = sorted(set(eg.tolist()))
        pick = []
        for _ in range(N_EDGES):
            c = groups[rng.integers(len(groups))]
            ix = np.where(eg == c)[0]
            pick.append(int(ix[rng.integers(len(ix))]))
        E = S['edges'][sorted(set(pick))]
        win = np.unique(E.ravel())
        loc = {int(v): i for i, v in enumerate(win)}
        pos = np.array([(loc[int(a)], loc[int(b)]) for a, b in E], int).reshape(-1, 2)
    else:
        hi = np.where(S['high'])[0]
        groups = sorted(set(g[hi].tolist()))
        win = []
        for _ in range(N_FALLBACK):
            c = groups[rng.integers(len(groups))]
            ix = hi[g[hi] == c]
            win.append(int(ix[rng.integers(len(ix))]))
        win = np.unique(win)
        pos = np.zeros((0, 2), int)
    gw = g[win]
    neg = np.array([(i, j) for i in range(len(win)) for j in range(i + 1, len(win)) if far(S, int(gw[i]), int(gw[j]))], int).reshape(-1, 2)
    return win, pos, neg


# ------------------------------------------------------------------ isolation helpers
@contextmanager
def frozen_bn(model):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    old = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, v in zip(bns, old):
            m.momentum = v


class URng:
    """own torch RNG stream for the U branch (CPU + current CUDA device)."""
    def __init__(self, seed):
        self.cuda = R.DEV.type == 'cuda'
        with torch.random.fork_rng(devices=[R.DEV] if self.cuda else []):
            torch.manual_seed(seed * 1000 + 31)
            self.cpu_state = torch.get_rng_state()
            self.cuda_state = torch.cuda.get_rng_state(R.DEV) if self.cuda else None

    @contextmanager
    def use(self):
        with torch.random.fork_rng(devices=[R.DEV] if self.cuda else []):
            torch.set_rng_state(self.cpu_state)
            if self.cuda:
                torch.cuda.set_rng_state(self.cuda_state, R.DEV)
            yield
            self.cpu_state = torch.get_rng_state()
            if self.cuda:
                self.cuda_state = torch.cuda.get_rng_state(R.DEV)


def margin(enc, W, d):
    was = enc.training
    Z = R.embed(enc, W['s'][d['lab']])                 # eval mode, no grad, no augmentation
    enc.train(was)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    y = d['ys'][d['lab']]
    A, B = Z[y == d['known'][0]], Z[y == d['known'][1]]
    return float(np.median(np.linalg.norm(A[:, None, :] - B[None], axis=2)))


# ------------------------------------------------------------------ training (= ab_r1.train_round, arm X, + U branch)
def train_round_u(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, S, Xu_t, m, nprng, urng, lam, log):
    src_idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    ys_t = torch.as_tensor(np.asarray(d['ys'], np.int64))
    sel_idx = torch.as_tensor(np.where(sel)[0])
    pa_t = torch.as_tensor(pa)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    labs = sorted(nnl)
    lmap = {l: i for i, l in enumerate(labs)}
    kn = torch.as_tensor([lmap[c] for c in d['known']])
    curve = []
    for step in range(AF.STEPS):
        enc.train(); head.train()
        bs = torch.cat([ix[torch.randint(len(ix), (AF.N_SRC_PER_CLASS,))] for ix in src_idx])
        bt = sel_idx[torch.randperm(len(sel_idx))[:AF.N_TGT]]
        xs, xt = Xs_t[bs.to(Xs_t.device)], Xa_t[bt.to(Xa_t.device)]
        y = torch.cat([ys_t[bs], pa_t[bt]])
        a = torch.cat([torch.ones(len(bs)), w_t[bt]])
        yi = torch.as_tensor([lmap[int(v)] for v in y])
        dom = torch.cat([torch.zeros(len(bs), dtype=torch.long), torch.ones(len(bt), dtype=torch.long)])
        h = enc(torch.cat([xs, xt]))
        z = head(h).cpu()
        loss = Q.supcon_x(z, yi, a, dom, kn)
        log['lx'].append(float(loss.detach()))
        if S['ok']:                                                       # ---- U branch
            win, pos, neg = draw(S, nprng)
            with urng.use(), frozen_bn(enc):
                hu = F.normalize(enc(Xu_t[torch.as_tensor(win, device=Xu_t.device)]), dim=1)
            lp = (hu[pos[:, 0]] - hu[pos[:, 1]]).norm(dim=1).pow(2).mean() if len(pos) else hu.sum() * 0.0
            dn = (hu[neg[:, 0]] - hu[neg[:, 1]]).norm(dim=1) if len(neg) else None
            ln = F.relu(m - dn).pow(2).mean() if len(neg) else hu.sum() * 0.0
            lu = (lp + ln).cpu()
            if step in GRAD_STEPS:                                        # diagnostic: grads not accumulated into .grad
                ps = [p_ for p_ in enc.parameters() if p_.requires_grad]
                gx = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                gu = torch.autograd.grad(lu, ps, retain_graph=True, allow_unused=True)
                nx = torch.sqrt(sum((g_ ** 2).sum() for g_ in gx if g_ is not None))
                nu = torch.sqrt(sum((g_ ** 2).sum() for g_ in gu if g_ is not None))
                log['rgrad'].append(float(lam * nu / (nx + 1e-12)))
            loss = loss + lam * lu
            log['lu_w'].append(float(lam * lu.detach()))
            log['pos'].append(len(pos)); log['neg'].append(len(neg)); log['lp'].append(float(lp.detach()))
            log['ln'].append(float(ln.detach()))
            log['act'].append(float((dn < m).float().mean()) if dn is not None else float('nan'))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}')
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    return curve


def train_xu(d, W, seed, pa_v2, K_u, lam):
    """= ab_r1.train_arm(arm 'X') + U."""
    X3 = AF.deshift(d['Xs'], d['Xa'], d['Xe'])
    S = structure(X3, d, pa_v2, K_u, seed)
    res0, _, info0 = AF.decide(*X3, d, seed, False)
    w0 = AF.confidence(X3[1], info0['cent'])
    torch.manual_seed(seed)
    pool = np.concatenate([W['s'][d['lab']], W['a']])
    mu, sd = AF.spec_stats(pool)
    enc = R.AugEnc(AF.SpecEnc(W['s'].shape[1], mu, sd), False).to(R.DEV)
    head = AF.proj_head().to(R.DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']).to(R.DEV), torch.as_tensor(W['a']).to(R.DEV)
    Xu_t = Xa_t[torch.as_tensor(S['Ua'], device=Xa_t.device)] if S['ok'] else None
    nprng, urng = np.random.default_rng([seed, 31]), URng(seed)
    pa, w, S3 = info0['pa'], w0, X3
    curves, ulog = [], []
    for rnd in range(1, AF.ROUNDS + 1):
        sel = w >= np.median(w)
        nnl = AF.nearest_label(S3[0], S3[1], d, pa)
        m = margin(enc, W, d) if S['ok'] else float('nan')
        lg = dict(pos=[], neg=[], lp=[], ln=[], act=[], lx=[], lu_w=[], rgrad=[])
        curves.append(train_round_u(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, S, Xu_t, m, nprng, urng, lam, lg)[-1])
        ulog.append(dict(round=rnd, m=m, rgrad=lg['rgrad'], **{f'mean_{k}': (float(np.nanmean(v)) if v else float('nan')) for k, v in lg.items() if k != 'rgrad'}))
        Z3 = AF.ztilde(R.embed(enc, W['s']), R.embed(enc, W['a']), R.embed(enc, W['e']))
        S3 = AF.concat(X3, Z3)
        res, _, info = AF.decide(*S3, d, seed, False)
        pa, w = info['pa'], AF.confidence(S3[1], info['cent'])
    return res['eval'], res0['eval'], X3, Z3, curves, S, ulog


def job(folder, out, unit, seed, lam=None):
    lam = LAM if lam is None else lam
    t0 = time.time()
    ds, d, W, v2 = Q.load_unit(folder, unit)
    final, pa, K_u = v2[seed]
    own, v1, X3, Z3, curves, S, ulog = train_xu(d, W, seed, pa, K_u, lam)
    o = dict(unit=unit, ds=ds, seed=seed, arm='XU', lam=lam, steps=AF.STEPS, plcat_own=own, loss_end=curves, device=str(R.DEV),
             v2=AF.metrics(final, d['ye'], d['known'], d['unknown'], int(final.max()) - 99 if (final >= 100).any() else 0),
             U=dict(ok=S['ok'], n_U=S['n_U'], n_groups=S['n_groups'], n_high=S.get('n_high'), n_edges=S.get('n_edges'),
                    edge_cover=S.get('edge_cover'), rounds=ulog))
    al, finals, groups = {}, {}, {}
    for a in R.ALPHAS:
        Rr = R.r_alpha(X3, Z3, a)
        fA, n_unk, _ = AF.regroup(Rr, d, final, pa, K_u, seed, None, None, AF.KMeans)
        ev = AF.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        al[str(a)] = dict(clu=ev['acc_unknown_clu'], nmi=ev['nmi'], n_unk=n_unk, shift_pl=R.shift_pl(Rr, d, pa, seed),
                          shift_true=R.shift_pl(Rr, d, pa, seed, d['ya']), **A2.indices(Rr, d, pa, K_u, seed))
        finals[f'final_a{a}'] = fA
        groups[a] = A2.groups_ta(Rr, d, pa, K_u, seed)[1]
    o['alpha'] = al
    star = min(R.ALPHAS, key=lambda a: (al[str(a)]['shift_pl'], a))
    o['alpha_star'], o['gated'] = star, al[str(star)]
    o['ari_hand'] = {str(a): float(adjusted_rand_score(groups[0.0], groups[a])) if len(groups[a]) else float('nan') for a in R.ALPHAS}
    o['t'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f'{unit}_s{seed}_XU.npz'), Zs=Z3[0].astype(np.float16), Za=Z3[1].astype(np.float16),
                        Ze=Z3[2].astype(np.float16), Ua=S['Ua'], g_hand=S['g'], ye=d['ye'], **finals)
    json.dump(o, open(os.path.join(out, f'{unit}_s{seed}_XU.json'), 'w'), default=float)
    return o


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=0); ap.add_argument('--lam', type=float, default=LAM)
    ap.add_argument('--units', default='')
    A = ap.parse_args()
    if A.device == 'cuda' and not torch.cuda.is_available():
        sys.exit('STOP: CUDA not available')
    R.DEV = torch.device(A.device)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    if A.steps:
        AF.STEPS = A.steps
    U = sorted(set(j[0] for j in Q.all_jobs()), key=lambda u: [p for p, _ in Q.PREFIX].index(next(p for p, _ in Q.PREFIX if u.startswith(p))))
    if A.units:
        U = [u for u in U if u in A.units.split(',')]
    def done(u, s):
        p = os.path.join(A.out, f'{u}_s{s}_XU.json')
        if not os.path.exists(p):
            return False
        o_ = json.load(open(p))
        if o_.get('lam') != A.lam or o_.get('steps') != AF.STEPS:
            sys.exit(f'STOP: {p} has lam={o_.get("lam")} steps={o_.get("steps")}, this run lam={A.lam} steps={AF.STEPS}; '
                     'move the old results away first')
        return True
    todo = [(u, s) for s in (0, 1, 2) for u in U if not done(u, s)]
    print(f'device {R.DEV}  lam {A.lam}  jobs to run {len(todo)} (of {3 * len(U)})', flush=True)
    t0 = time.time()
    for k, (u, s) in enumerate(todo, 1):
        o = job(A.data, A.out, u, s, A.lam)
        el = time.time() - t0
        print(f'[{k}/{len(todo)}] XU {u} seed {s}: {o["t"]:.0f}s  edges {o["U"]["n_edges"]}  '
              f'(elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
    print('done', round((time.time() - t0) / 60, 1), 'min', flush=True)
