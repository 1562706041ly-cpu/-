"""Tiny smoke test on SYNTHETIC data only (no real features are read)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score
import v33

g = np.random.default_rng(123)
D = 20
mus = g.standard_normal((5, D)) * 3


def make(n, shift):
    y = g.integers(0, 5, n)
    return mus[y] + g.standard_normal((n, D)) + shift, y


Xs, ys = make(400, 0)
Xa, ya = make(300, 1.0)
Xe, ye = make(200, 1.0)
lab = np.zeros(400, bool)
for c in (0, 1):
    lab[np.where(ys == c)[0][:30]] = True
inst = np.array([f'i{k % 3}' for k in range(400)])
d = dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=ys, lab=lab, ya=ya, ye=ye, inst_s=inst, known=[0, 1], unknown=[2, 3, 4])
Ss, Sa, Se = v33.deshift(Xs, Xa, Xe)

# energy: chord V-statistic vs brute force; non-negativity; identity to mean diff must NOT hold
P, Q = Ss[:7], Ss[7:20]
bf = 2 * np.mean([np.linalg.norm(p - q) for p in P for q in Q]) - np.mean([np.linalg.norm(p - q) for p in P for q in P]) \
    - np.mean([np.linalg.norm(p - q) for p in Q for q in Q])
assert abs(bf - v33.energy(P, Q)) < 1e-10 and v33.energy(P, Q) >= -1e-12
print('energy ok', v33.energy(P, Q), 'mean-diff^2', np.sum((P.mean(0) - Q.mean(0)) ** 2), 'U', v33.energy(P, Q, True))

tau_s, lo = v33.tau_source(Ss, d)
print('tau_s', tau_s, [(o['c'], o['inst'], o['n_p'], o['n_q'], round(o['E'], 4)) for o in lo])

# matching unit tests
E = np.array([[0.1, 0.5], [0.2, 0.6], [0.9, 0.3], [0.8, 0.95], [0.7, 0.99]])
assert v33.match_MO(E, 0.25)[0] == {0: 0, 1: 0, 2: 1} and v33.match_MO(E, 0.25)[1][0]['c'] == 1
assert v33.match_MO(E, 0.35)[0] == {0: 0, 1: 0, 2: 1} and v33.match_MO(E, 0.35)[1] == []
assert v33.match_MO(E, 0.05)[0] == {0: 0, 2: 1}
assert v33.match_MO(E, 10)[0] == {0: 0, 1: 0, 2: 1, 3: 0, 4: 0}
E2 = np.array([[0.1, 0.2], [0.15, 0.3], [0.2, 0.9]])          # all clusters prefer class 0
assert v33.match_MO(E2, 1.0)[0] == {0: 1, 1: 0, 2: 0}           # class 1 takes min E(j,1) among clusters of class 0
assert v33.match_MOnotau(E) == {0: 0, 1: 0}
assert v33.match_OO(E) == {0: 0, 2: 1}


# evaluation: for one-to-one maps must equal enc.evaluate_idx formulas (copied here, enc imports torch)
def evaluate_idx(pred, ye, idx_map, K, known, unknown):
    pred_known = np.array([idx_map.get(int(c), -1) for c in pred])
    isk = np.isin(ye, known)
    acc_k = float((pred_known[isk] == ye[isk]).mean())
    rec_u = float((pred_known[~isk] == -1).mean())
    H = 0.0 if acc_k + rec_u == 0 else 2 * acc_k * rec_u / (acc_k + rec_u)
    uc = [c for c in range(K) if c not in idx_map]
    yu, cu = ye[~isk], pred[~isk]
    M = np.array([[np.sum((cu == c) & (yu == u)) for u in unknown] for c in uc])
    r, ci = linear_sum_assignment(-M)
    return dict(acc_known=acc_k, rec_unknown=rec_u, H=H, acc_unknown_clu=float(M[r, ci].sum() / len(yu)),
                nmi=float(normalized_mutual_info_score(ye, pred)))


for K in (5, 10, 15):
    r = v33.run_K(Ss, Sa, Se, d, K, 0, 1.5 * tau_s)
    pe = v33.nearest(Se, np.array(0))if False else None
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Sa)
    pe = v33.nearest(Se, km.cluster_centers_)
    vm = {int(q): v for q, v in r['OO']['vmap'].items()}
    ref = evaluate_idx(pe, ye, vm, K, [0, 1], [2, 3, 4])
    assert all(abs(ref[k] - r['OO']['eval'][k]) < 1e-12 for k in ref), (ref, r['OO']['eval'])
    for tag in ('OO', 'MO', 'MOnotau', 'D_MO', 'D_OO'):
        ev = r[tag]['eval']
        print(K, tag, {k: round(v, 3) for k, v in ev.items()}, r[tag]['diag']['n_claimed'])
    print('  fallback', r['MO_fallback'], 'purity', round(r['purity'], 3))
print('smoke ok')
