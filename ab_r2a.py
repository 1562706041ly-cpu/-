"""r2 stage A (descriptive, register_r2a.md): rerun arm X of r1 (ab_r1.train_arm unchanged) on the 48 development units,
seeds 0-2, and for every alpha compute label-free candidate quality indices of the regrouping, next to the truth metric.
Nothing here selects anything; the indices are analysed afterwards in the sandbox to decide which (if any) enters Q.
Candidates (T_adapt windows that v2 calls unknown, representation r_alpha, groups after the frozen regroup):
  n_groups   number of unknown groups after the rho_s merge
  shift_pl   = ab_run.shift_pl (pseudo-label cross-speed shift / rho_s)
  stab       mean ARI between the full grouping and 5 regroupings on 80 % subsamples (default_rng([seed, 7, b]))
  sil        silhouette (euclidean) of the groups (NaN if 1 group)
  sep        mean pairwise energy distance between groups / rho_s (NaN if 1 group)
  within     mean over groups (>= 20 windows) of the 2-means split-half energy of the group / rho_s
             (the same statistic that defines rho_s, applied to the target groups)
Usage: python ab_r2a.py <data folder> <out folder> [--device cuda] [--steps N] [--units ...]"""
import argparse, json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch                                                    # noqa: E402
import ab_r1 as Q                                               # noqa: E402  (r1, unchanged)
import ab_run as R                                              # noqa: E402  (frozen)
import ab_frozen as AF                                          # noqa: E402  (frozen)
from sklearn.metrics import adjusted_rand_score, silhouette_score   # noqa: E402


def groups_ta(Rr, d, pa, K_u, seed, idx=None):
    """T_adapt part of ab_frozen.regroup: k-means (K_u) on v2's unknown T_adapt windows, rho_s merge."""
    Ua = np.where(pa >= 100)[0] if idx is None else idx
    if K_u <= 1 or len(Ua) < max(K_u, 2):
        return Ua, np.zeros(len(Ua), int), None
    Ra = Rr[1][Ua]
    km = AF.KMeans(n_clusters=K_u, n_init=10, random_state=seed).fit(Ra)
    sub = AF.subsamples(Ra, km.labels_, K_u, seed)
    rho, _ = AF.rho_source(Rr[0], d, seed)
    g, _ = AF.merge_unknown(list(range(K_u)), sub, rho)
    return Ua, np.array([g[int(q)] for q in km.labels_]), rho


def indices(Rr, d, pa, K_u, seed):
    Ua, gl, rho = groups_ta(Rr, d, pa, K_u, seed)
    if rho is None:
        rho, _ = AF.rho_source(Rr[0], d, seed)
    out = dict(n_groups=int(len(set(gl.tolist()))) if len(gl) else 0)
    ar = []
    for b in range(5):
        if len(Ua) < 10:
            break
        idx = np.sort(np.random.default_rng([seed, 7, b]).choice(Ua, int(0.8 * len(Ua)), replace=False))
        _, g2, _ = groups_ta(Rr, d, pa, K_u, seed, idx)
        ar.append(adjusted_rand_score(gl[np.searchsorted(Ua, idx)], g2))
    out['stab'] = float(np.mean(ar)) if ar else float('nan')
    ng = out['n_groups']
    X = Rr[1][Ua]
    rng = np.random.default_rng(0)
    cap = lambda Y: Y[rng.choice(len(Y), min(300, len(Y)), replace=False)]
    out['sil'] = float(silhouette_score(X, gl)) if 2 <= ng < len(X) else float('nan')
    G = [X[gl == g] for g in sorted(set(gl.tolist()))]
    out['sep'] = float(np.mean([AF.energy(cap(G[i]), cap(G[j])) for i in range(ng) for j in range(i + 1, ng)]) / rho) if ng >= 2 else float('nan')
    w = []
    for Y in G:
        if len(Y) >= 20:
            lab = AF.KMeans(n_clusters=2, n_init=10, random_state=seed).fit(Y).labels_
            if min((lab == 0).sum(), (lab == 1).sum()) >= 2:
                w.append(AF.energy(cap(Y[lab == 0]), cap(Y[lab == 1])) / rho)
    out['within'] = float(np.mean(w)) if w else float('nan')
    return out


def job(folder, out, unit, seed):
    t0 = time.time()
    ds, d, W, v2 = Q.load_unit(folder, unit)
    final, pa, K_u = v2[seed]
    own, v1, X3, Z3, curves = Q.train_arm(d, W, seed, 'X')
    o = dict(unit=unit, ds=ds, seed=seed, arm='X', plcat_own=own, loss_end=curves, device=str(R.DEV),
             v2=AF.metrics(final, d['ye'], d['known'], d['unknown'], int(final.max()) - 99 if (final >= 100).any() else 0))
    al = {}
    for a in R.ALPHAS:
        Rr = R.r_alpha(X3, Z3, a)
        fA, n_unk, _ = AF.regroup(Rr, d, final, pa, K_u, seed, None, None, AF.KMeans)
        ev = AF.metrics(fA, d['ye'], d['known'], d['unknown'], n_unk)
        al[str(a)] = dict(clu=ev['acc_unknown_clu'], nmi=ev['nmi'], n_unk=n_unk, shift_pl=R.shift_pl(Rr, d, pa, seed),
                          shift_true=R.shift_pl(Rr, d, pa, seed, d['ya']), **indices(Rr, d, pa, K_u, seed))
    o['alpha'] = al
    o['t'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(o, open(os.path.join(out, f'{unit}_s{seed}_X.json'), 'w'), default=float)
    return o


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=0); ap.add_argument('--units', default='')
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
    todo = [(u, s) for s in (0, 1, 2) for u in U if not os.path.exists(os.path.join(A.out, f'{u}_s{s}_X.json'))]
    print(f'device {R.DEV}  jobs to run {len(todo)} (of {3 * len(U)})', flush=True)
    t0 = time.time()
    for k, (u, s) in enumerate(todo, 1):
        o = job(A.data, A.out, u, s)
        el = time.time() - t0
        print(f'[{k}/{len(todo)}] X {u} seed {s}: {o["t"]:.0f}s  (elapsed {el / 60:.1f} min, left ~{el / k * (len(todo) - k) / 60:.0f} min)', flush=True)
    print('done', round((time.time() - t0) / 60, 1), 'min', flush=True)
