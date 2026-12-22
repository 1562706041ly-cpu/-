"""Descriptive check (B-check): can a label-free cross-speed shift estimate choose the CNN weight alpha?
R_cat = L2([L2(x~), L2(z~_CNN)]) -> x = sqrt2 * R[:, :p], z = sqrt2 * R[:, p:]; r_alpha = [sqrt(1-a) x, sqrt(a) z]
(alpha = 0.5 equals R_cat exactly; alpha = 0: hand features x~ only). For alpha in {0, .25, .5, .75, 1}:
  clu      : acc_unknown_clu after run_a.regroup of v2's unknown windows in r_alpha (truth, description)
  shift_pl : mean over known c of energy(labelled source c, T_adapt windows with v2 pseudo-label c) / rho_s  (NO labels)
  shift_tr : same with true T_adapt labels (description)
Pools <= 300 windows, rng 0."""
import json, glob, os, sys
import numpy as np
from multiprocessing import get_context
sys.path.insert(0, '/projects/sandbox/ac-dev')
AL = (0.0, 0.25, 0.5, 0.75, 1.0)


def one(path):
    import common_ac as C, run_a as RA
    from common_ac import v33, v34, KMeans
    z = np.load(path); b = os.path.basename(path)[:-4]
    if 'runs_diag' in path:
        ds = 'motor'; ys, lab, K_u = z['ys'], z['lab'], int(z['K_u']); seed = int(b.split('_s')[-1])
    else:
        o = json.load(open(path[:-4] + '.json')); ds = 'pump'; seed, K_u = o['seed'], o['K_u']
        d0 = C.load_task(o['task'], o['split']); ys, lab = d0['ys'], d0['lab']
    d = dict(ys=ys, lab=lab, known=[0, 1], unknown=[2, 3, 4])
    final, pa, ye, ya = z['final_v2'], z['pa_v2'], z['ye'], z['ya']
    Rc = [z[f'R_cat_{q}'].astype(np.float64) for q in 'sae']
    p = Rc[0].shape[1] - 64
    out = dict(ds=ds, run=b)
    for a in AL:
        R = [np.concatenate([np.sqrt(1 - a) * np.sqrt(2) * X[:, :p], np.sqrt(a) * np.sqrt(2) * X[:, p:]], 1) for X in Rc]
        R = [X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12) for X in R]
        fA, n_unk, info = RA.regroup(R, d, final, pa, K_u, seed, v33, v34, KMeans)
        ev = C.metrics(fA, ye, [0, 1], [2, 3, 4], n_unk)
        rho, _ = v34.rho_source(R[0], d, seed)
        rng = np.random.default_rng(0)
        cap = lambda X: X[rng.choice(len(X), min(300, len(X)), replace=False)]
        spl = np.mean([v33.energy(cap(R[0][lab & (ys == k)]), cap(R[1][pa == k])) for k in (0, 1)]) / rho
        str_ = np.mean([v33.energy(cap(R[0][lab & (ys == k)]), cap(R[1][ya == k])) for k in (0, 1)]) / rho
        out[str(a)] = dict(clu=ev['acc_unknown_clu'], n_groups=int(n_unk), shift_pl=float(spl), shift_tr=float(str_))
    out['v2_clu'] = C.metrics(final, ye, [0, 1], [2, 3, 4], int(final.max()) - 99 if (final >= 100).any() else 0)['acc_unknown_clu']
    return out


if __name__ == '__main__':
    P = sorted(glob.glob('/projects/sandbox/ac-dev/runs_a/*.npz')) + sorted(glob.glob('/projects/sandbox/motor/runs_diag/*.npz'))
    with get_context('spawn').Pool(6) as pl:
        R = pl.map(one, P)
    json.dump(R, open('/projects/sandbox/ac-dev/diag_alpha.json', 'w'), default=float)
    A = [str(a) for a in AL]
    for ds in ('pump', 'motor'):
        S = [o for o in R if o['ds'] == ds]
        print(f'== {ds} (n {len(S)})  v2 clu {np.mean([o["v2_clu"] for o in S]):.3f}')
        for a in A:
            print(f'  alpha {a:4s} clu {np.mean([o[a]["clu"] for o in S]):.3f} groups {np.mean([o[a]["n_groups"] for o in S]):.2f}'
                  f' shift_pl {np.mean([o[a]["shift_pl"] for o in S]):.3f} shift_tr {np.mean([o[a]["shift_tr"] for o in S]):.3f}')
        pick = [min(A, key=lambda a: o[a]['shift_pl']) for o in S]
        print('  argmin shift_pl alpha counts', {a: pick.count(a) for a in A},
              ' gated clu %.3f' % np.mean([o[a]['clu'] for o, a in zip(S, pick)]),
              ' oracle %.3f' % np.mean([max(o[a]['clu'] for a in A) for o in S]))
        g = np.array([o['0.5']['clu'] - o['0.0']['clu'] for o in S]); s = np.array([o['0.0']['shift_pl'] - o['0.5']['shift_pl'] for o in S])
        bin_ = [o['0.5']['clu'] if o['0.5']['shift_pl'] < o['0.0']['shift_pl'] else o['0.0']['clu'] for o in S]
        print(f'  binary gate (cat iff shift_pl lower) clu {np.mean(bin_):.3f}, picks cat {np.mean(s > 0):.2f}, sign agree {np.mean(np.sign(s) == np.sign(g)):.2f}')
        print('  corr shift_pl vs shift_tr over runs/alpha: %.2f' % np.corrcoef([o[a]['shift_pl'] for o in S for a in A], [o[a]['shift_tr'] for o in S for a in A])[0, 1])
