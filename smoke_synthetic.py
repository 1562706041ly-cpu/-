"""Smoke test on SYNTHETIC data only (no real features are read). Checks program logic of v34."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import v34

g = np.random.default_rng(123)
D = 20
mus = g.standard_normal((5, D)) * 3


def make(n, shift):
    y = g.integers(0, 5, n)
    return mus[y] + g.standard_normal((n, D)) + shift, y


# --- Otsu
t, below, _ = v34.otsu_split([0.1, 0.11, 0.12, 1.0, 1.1])
assert below.tolist() == [True, True, True, False, False], below
t, below, _ = v34.otsu_split([1.0, 0.1, 1.1, 0.12, 0.11])
assert below.tolist() == [False, True, False, True, True]
# brute-force check against an independent implementation
for _ in range(200):
    e = np.exp(g.standard_normal(g.integers(3, 16)))
    le = np.log(e); s = np.sort(le)
    vs = [(i / len(s)) * (1 - i / len(s)) * (s[:i].mean() - s[i:].mean()) ** 2 for i in range(1, len(s))]
    i = int(np.argmax(vs)) + 1
    t, below, _ = v34.otsu_split(e)
    assert below.sum() == i and np.all(le[below] < le[~below].min())

# --- match_OT
E = np.array([[0.1, 0.5], [0.12, 0.6], [0.9, 0.3], [0.8, 0.95], [0.7, 0.99]])
vm, info = v34.match_OT(E)            # log e: -2.3,-2.12,-1.2,-0.36,-0.05 -> low {0,1}? check fallback
print('OT', vm, info)
assert all(v == 0 for q, v in vm.items() if q in (0, 1)) and 1 in vm.values() and len(vm) < 5
E2 = np.array([[0.1, 0.2], [0.11, 0.3], [0.12, 0.25], [0.13, 0.9], [5.0, 4.0]])   # Otsu: 4 low (class 0), 1 high
vm2, i2 = v34.match_OT(E2, True)
vm2n, i2n = v34.match_OT(E2, False)
print('OT E2', vm2, i2['log'], '| noMin', vm2n, i2n['log'])
assert vm2n == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}                   # step 3 gives cluster 4 to class 1 -> no unknown
assert len(vm2) == 4 and i2['log'][-1]['step'] == 4 and 1 in vm2.values() and 0 in vm2.values()

# --- merging
A = [g.standard_normal((50, 5)) + m for m in ([0] * 5, [0.05] * 5, [6] * 5, [6.1] * 5, [20] * 5)]
A = [v34.v33.norm(a) for a in A]
grp, Dm = v34.merge_unknown([0, 1, 2, 3, 4], A, 0.05)
print('merge', grp, np.round(Dm, 3))
grp1, _ = v34.merge_unknown([3], A, 1.0)
assert grp1 == {3: 0}
grpall, _ = v34.merge_unknown([0, 1, 2], A, 1e9)
assert len(set(grpall.values())) == 1
grpnone, _ = v34.merge_unknown([0, 1, 2], A, -1)
assert len(set(grpnone.values())) == 3

# --- end-to-end on synthetic features
Xs, ys = make(400, 0)
Xa, ya = make(300, 1.0)
Xe, ye = make(200, 1.0)
lab = np.zeros(400, bool)
for c in (0, 1):
    lab[np.where(ys == c)[0][:30]] = True
d = dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=ys, lab=lab, ya=ya, ye=ye, inst_s=np.array(['i0'] * 400), known=[0, 1], unknown=[2, 3, 4])
Ss, Sa, Se = v34.v33.deshift(Xs, Xa, Xe)
rho, rd = v34.rho_source(Ss, d, 0)
print('rho', rho, rd)
for K in (5, 10, 15):
    r = v34.run_K(Ss, Sa, Se, d, K, 0, rho)
    # subsample identical to energy_matrix: recompute E from subsamples
    from sklearn.cluster import KMeans
    la = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Sa).labels_
    sub = v34.subsamples(Sa, la, K, 0)
    P = [Ss[lab & (ys == k)] for k in (0, 1)]
    Er = np.array([[v34.v33.energy(sub[q], p) for p in P] for q in range(K)])
    assert np.allclose(Er, np.array(r['E']), atol=1e-14)
    for tag in ('OT', 'OTnoMin', 'OTnoMerge', 'MOnotau', 'OO'):
        print(K, tag, {k: round(v, 3) for k, v in r[tag]['eval'].items()}, 'cdec', r[tag]['cdec']['acc'],
              'groups', r[tag]['merge']['n_groups'], 'mixed', r[tag]['merge']['n_mixed_groups'])
print('smoke ok')
