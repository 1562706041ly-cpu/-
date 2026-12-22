"""Descriptive diagnosis (uses target labels; no decision is changed): why hand + CNN helps on the pump and not on
the motor. Per run and representation R (hand, z = CNN only [pump], cat):
  rho        : rho_s (v34.rho_source, as in the method)
  split_u    : mean over true unknown classes of energy(2-means halves of the class in T_adapt) / rho  (>1: class split)
  sep_u      : min over pairs of true unknown classes of energy(class a, class b) / rho              (>1: separable)
  shift_k    : mean over known classes of energy(labelled source windows of c, T_adapt windows of c) / rho
  knn_u      : 5-fold 5-NN accuracy of the true unknown labels on T_adapt unknown windows
Pools <= 300 windows (rng 0)."""
import json, glob, os, sys
import numpy as np
from multiprocessing import get_context
sys.path.insert(0, '/projects/sandbox/ac-dev')


def one(path):
    import common_ac as C
    from common_ac import v33, v34
    from sklearn.cluster import KMeans
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score
    z = np.load(path); b = os.path.basename(path)[:-4]
    if 'runs_diag' in path:
        ds = 'motor'; ys, lab = z['ys'], z['lab']; reps = ('hand', 'cat')
    else:
        o = json.load(open(path[:-4] + '.json')); ds = 'pump'
        d0 = C.load_task(o['task'], o['split']); ys, lab = d0['ys'], d0['lab']; reps = ('hand', 'z', 'cat')
    ya = z['ya']; rng = np.random.default_rng(0)
    cap = lambda X: X[rng.choice(len(X), min(300, len(X)), replace=False)]
    d = dict(ys=ys, lab=lab, known=[0, 1])
    out = dict(ds=ds, run=b)
    for r in reps:
        S, A = z[f'R_{r}_s'], z[f'R_{r}_a']
        rho, _ = v34.rho_source(S, d, 0)
        sp = []
        for u in (2, 3, 4):
            X = A[ya == u]
            l = KMeans(2, n_init=10, random_state=0).fit(X).labels_
            sp.append(v33.energy(cap(X[l == 0]), cap(X[l == 1])) / rho)
        se = min(v33.energy(cap(A[ya == a]), cap(A[ya == c])) for a, c in ((2, 3), (2, 4), (3, 4))) / rho
        sh = np.mean([v33.energy(cap(S[lab & (ys == k)]), cap(A[ya == k])) for k in (0, 1)]) / rho
        m = ya >= 2
        kn = cross_val_score(KNeighborsClassifier(5), A[m], ya[m], cv=5).mean()
        out[r] = dict(rho=rho, split_u=float(np.mean(sp)), sep_u=float(se), shift_k=float(sh), knn_u=float(kn))
    return out


if __name__ == '__main__':
    P = sorted(glob.glob('/projects/sandbox/ac-dev/runs_a/*.npz')) + sorted(glob.glob('/projects/sandbox/motor/runs_diag/*.npz'))
    with get_context('spawn').Pool(6) as p:
        R = p.map(one, P)
    json.dump(R, open('/projects/sandbox/ac-dev/diag_fusion.json', 'w'), default=float)
    for ds in ('pump', 'motor'):
        S = [o for o in R if o['ds'] == ds]
        for r in ('hand', 'z', 'cat'):
            if r in S[0]:
                print(ds, r, ' '.join(f"{k} {np.mean([o[r][k] for o in S]):.3f}" for k in ('rho', 'split_u', 'sep_u', 'shift_k', 'knn_u')))
