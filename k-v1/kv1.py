"""K-v1 (design-v3/addendum_k_v1.md, sha256 cdadbdd2...): K selection rules for the method v1 decision pipeline.
One job = (split, seed). Outputs runs/<split>_s<seed>.json.

decide(K, Sa_idx=None, premerge=False): method v1 decision (v34 OT + merging) with any K, optionally on a T_adapt subsample;
premerge=True = R-merge (all K clusters merged by average link at rho_s first, then decision on the merged clusters).
Reproduction check: decide(10) on the full data must equal v40.method_v1 (frozen method v1) exactly.
Read-only imports of v33 / v34 / v40 (nothing written there).
"""
import json
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
import v40                                                    # noqa: E402
from v40 import v33, v34, EV, KMeans                          # noqa: E402
from sklearn.metrics import adjusted_rand_score               # noqa: E402

OUT = '/projects/sandbox/k-v1'
KS = (6, 8, 10, 12, 15, 20)
B = 10
FRAC = 0.8
SEEDS = (0, 1, 2)


def decide(Ss, Sa, Se, d, seed, K, premerge=False, rho=None):
    """Returns (pa: final category per Sa row, pe: final category per Se row or None, info)."""
    known = d['known']
    if rho is None:
        rho, _ = v34.rho_source(Ss, d, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(Sa)
    cent, la = km.cluster_centers_, km.labels_
    if premerge:
        sub0 = v34.subsamples(Sa, la, K, seed)
        grp, _ = v34.merge_unknown(list(range(K)), sub0, rho)     # all clusters, average link, cut at rho_s
        la = np.array([grp[int(q)] for q in la])
        cmap = grp
        K2 = len(set(grp.values()))
    else:
        cmap = {q: q for q in range(K)}
        K2 = K
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    info = dict(K=K, K_after_premerge=K2)
    if K2 < len(known) + 1:                                       # decision needs >= C + 1 clusters (decisions 3)
        info['degenerate'] = True
        ot = {q: int(np.argmin([v33.energy(Sa[la == q], p) for p in P])) for q in range(K2)}
        g = {}
    else:
        E, _ = v33.energy_matrix(Sa, la, K2, P, seed)
        sub = v34.subsamples(Sa, la, K2, seed)
        ot, _ = v34.match_OT(E, True)
        g, _ = v34.merge_unknown([q for q in range(K2) if q not in ot], sub, rho)
    lab = lambda q: known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)]
    pa = np.array([lab(q) for q in la], np.int64)
    pe = None
    if Se is not None:
        pe = np.array([lab(cmap[int(q)]) for q in v33.nearest(Se, cent)], np.int64)
    info['n_unknown_cat'] = len(set(g.values()))
    return pa, pe, info


def run_job(args):
    sp, seed = args
    t0 = time.time()
    d = v33.load(sp)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    rho, _ = v34.rho_source(Ss, d, seed)
    out = dict(split=sp, seed=seed, rho_s=rho, fixed={}, stab={}, merge=None)
    ev = lambda pe, n: EV.evaluate_final(pe, d['ye'], d['known'], d['unknown'], n)
    # fixed-K curve (descriptive) + reproduction check at K = 10
    for K in KS:
        pa, pe, info = decide(Ss, Sa, Se, d, seed, K, rho=rho)
        out['fixed'][K] = dict(eval=ev(pe, info['n_unknown_cat']), info=info)
        if K == 10:
            ref, refinal = v40.method_v1(Ss, Sa, Se, d, seed)
            out['repro_k10_exact'] = bool(np.array_equal(refinal, pe))
            assert out['repro_k10_exact'], 'K = 10 does not reproduce method v1'
    # R-stab: B bootstrap 80 % subsamples of T_adapt (with replacement), ARI of final categories on common windows
    n = len(Sa)
    subs = [np.random.default_rng(seed + 1000 * b).choice(n, int(FRAC * n), replace=True) for b in range(B)]
    for K in KS:
        labs = []
        for idx in subs:
            pa, _, _ = decide(Ss, Sa[idx], None, d, seed, K, rho=rho)
            m = {}
            for i, l in zip(idx, pa):
                m[int(i)] = int(l)                                  # duplicates share features -> same category
            labs.append(m)
        aris = []
        for a in range(B):
            for b in range(a + 1, B):
                com = sorted(set(labs[a]) & set(labs[b]))
                aris.append(adjusted_rand_score([labs[a][i] for i in com], [labs[b][i] for i in com]))
        out['stab'][K] = float(np.mean(aris))
    best = max(out['stab'].values())
    out['stab_K'] = min(K for K in KS if out['stab'][K] >= best - 0.01)
    out['stab_eval'] = out['fixed'][out['stab_K']]['eval']
    # R-merge
    pa, pe, info = decide(Ss, Sa, Se, d, seed, 20, premerge=True, rho=rho)
    out['merge'] = dict(eval=ev(pe, info['n_unknown_cat']), info=info)
    out['t'] = time.time() - t0
    os.makedirs(f'{OUT}/runs', exist_ok=True)
    json.dump(out, open(f'{OUT}/runs/{sp}_s{seed}.json', 'w'), default=float)
    return sp, seed, out['t']


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [(sp, s) for sp in EV.SPL for s in SEEDS]
    if len(sys.argv) > 2:
        a, b = int(sys.argv[1]), int(sys.argv[2]); todo = todo[a:b]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/runs/{x[0]}_s{x[1]}.json')]
    with mp.get_context('spawn').Pool(6) as pool:
        for sp, s, t in pool.imap_unordered(run_job, todo):
            print(sp, s, f'{t:.0f}s', flush=True)
