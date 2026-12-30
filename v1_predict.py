"""Frozen v1 prediction without any target label. Same calls, same order as ab_frozen.decide(use_c=False)
(which is a verbatim copy of the sandbox code but also computes metrics, so it cannot be used label-free)."""
import numpy as np
from sklearn.cluster import KMeans
import ab_frozen as AF


def predict(d, seed):
    Ss, Sa, Se = AF.deshift(d['Xs'], d['Xa'], d['Xe'])
    known, K = d['known'], AF.K
    rho, _ = AF.rho_source(Ss, d, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = AF.energy_matrix(Sa, la, K, P, seed)
    sub = AF.subsamples(Sa, la, K, seed)
    pe = AF.nearest(Se, cent)
    ot, info = AF.match_OT(E, True)                     # Otsu + fallback steps 3 and 4 (unchanged)
    g, _ = AF.merge_unknown([q for q in range(K) if q not in ot], sub, rho)
    lab_of = lambda q: known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)]
    final = np.array([lab_of(q) for q in pe], np.int64)  # T_eval
    pa = np.array([lab_of(q) for q in la], np.int64)     # T_adapt
    return dict(final=final, pa=pa, la=la, E=E, rho=rho, otsu_t=info['t'], fallback=info['log'],
                n_unk=len(set(g.values())), reject_frac=float((final >= 100).mean()))
