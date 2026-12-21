"""A2 diagnostics (descriptive). For every run (centrifugal runs_a: 36; motor runs_diag: 36) and representation
R in {hand, cat}: regroup v2's unknown windows (= run_a.regroup), truth metric acc_unknown_clu (labels, description
only), and label-free criteria computed on T_adapt only:
  n_groups   : number of unknown groups after the rho_s merge
  stab       : mean ARI between the full-data grouping of T_adapt unknown windows and 10 regroupings on 80 % subsamples
               (rng([seed, 7, b])), compared on the shared windows
  sil        : silhouette of the T_adapt unknown windows w.r.t. their groups (euclidean), NaN if 1 group
  sep        : mean pairwise energy distance between groups / rho_s (NaN if 1 group)
  src_knn    : 5-NN leave-one-out accuracy of the labelled source windows (known classes) in R
Output: diag_a2.json"""
import json, glob, os, sys, time
import numpy as np
from multiprocessing import get_context
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/ac-dev')


def group_ta(R_s, R_a, d, pa, K_u, seed, v33, v34, KMeans, idx=None):
    Ua = np.where(pa >= 100)[0] if idx is None else idx
    Ra = R_a[Ua]
    if K_u <= 1 or len(Ua) < max(K_u, 2):
        return Ua, np.zeros(len(Ua), int), None
    km = KMeans(n_clusters=K_u, n_init=10, random_state=seed).fit(Ra)
    sub = v34.subsamples(Ra, km.labels_, K_u, seed)
    rho, _ = v34.rho_source(R_s, d, seed)
    g, _ = v34.merge_unknown(list(range(K_u)), sub, rho)
    return Ua, np.array([g[int(q)] for q in km.labels_]), rho


def one(path):
    import common_ac as C, run_a as RA
    from common_ac import v33, v34, KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score
    z = np.load(path)
    b = os.path.basename(path)[:-4]
    if 'runs_diag' in path:
        tgt, sp, s = b.split('_'); ds, task, seed = 'motor', f'2000to{tgt}', int(s[1:])
        ys, lab, K_u = z['ys'], z['lab'], int(z['K_u'])
    else:
        o = json.load(open(path[:-4] + '.json'))
        ds, task, sp, seed, K_u = 'pump', o['task'], o['split'], o['seed'], o['K_u']
        d0 = C.load_task(task, sp); ys, lab = d0['ys'], d0['lab']
    d = dict(ys=ys, lab=lab, known=[0, 1], unknown=[2, 3, 4])
    final, pa, ye = z['final_v2'], z['pa_v2'], z['ye']
    out = dict(ds=ds, task=task, split=sp, seed=seed, K_u=K_u)
    for rep in ('hand', 'cat'):
        R = [z[f'R_{rep}_{p}'] for p in 'sae']
        fA, n_unk, _ = RA.regroup(R, d, final, pa, K_u, seed, v33, v34, KMeans)
        ev = C.metrics(fA, ye, [0, 1], [2, 3, 4], n_unk)
        Ua, gl, rho = group_ta(R[0], R[1], d, pa, K_u, seed, v33, v34, KMeans)
        r = dict(clu=ev['acc_unknown_clu'], nmi=ev['nmi'], n_groups=int(len(set(gl))))
        aris = []
        rng_n = len(Ua)
        for bb in range(10):
            idx = np.sort(np.random.default_rng([seed, 7, bb]).choice(Ua, int(0.8 * rng_n), replace=False))
            _, g2, _ = group_ta(R[0], R[1], d, pa, K_u, seed, v33, v34, KMeans, idx)
            pos = np.searchsorted(Ua, idx)
            aris.append(adjusted_rand_score(gl[pos], g2))
        r['stab'] = float(np.mean(aris))
        ng = len(set(gl))
        r['sil'] = float(silhouette_score(R[1][Ua], gl)) if ng >= 2 else float('nan')
        if ng >= 2:
            rng = np.random.default_rng(0)
            P = [R[1][Ua][gl == g] for g in sorted(set(gl))]
            P = [p[rng.choice(len(p), min(300, len(p)), replace=False)] for p in P]
            r['sep'] = float(np.mean([v33.energy(P[i], P[j]) for i in range(ng) for j in range(i + 1, ng)]) / rho)
        else:
            r['sep'] = float('nan')
        Xl, yl = R[0][lab], ys[lab]
        r['src_knn'] = float(cross_val_score(KNeighborsClassifier(5), Xl, yl, cv=5).mean())
        out[rep] = r
    return out


if __name__ == '__main__':
    P = sorted(glob.glob('/projects/sandbox/ac-dev/runs_a/*.npz')) + sorted(glob.glob('/projects/sandbox/motor/runs_diag/*.npz'))
    t0 = time.time()
    with get_context('spawn').Pool(6) as p:
        res = p.map(one, P)
    json.dump(res, open('/projects/sandbox/ac-dev/diag_a2.json', 'w'), default=float)
    print(len(res), round(time.time() - t0), 's')
