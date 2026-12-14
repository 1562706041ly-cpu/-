"""v6.0 (design-v3/addendum_v6_0.md): record-level aggregation. Arms W (= method v1), W-vote, R. Datasets cs, pu."""
import json, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v40-cs')
sys.path.insert(0, '/projects/sandbox/pu-v1')
import v40                                                    # noqa: E402
from v40 import v33, v34, EV, KMeans                          # noqa: E402

OUT = '/projects/sandbox/v60/runs'
K0 = 10


def records(ds, sp, d):
    if ds == 'cs':
        s = np.load(f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz')
        p, r = s['part_tgt'], s['meta_tgt']['record'].astype(str)
        return r[p == 0], r[p == 1]
    import pu_data as PD
    key = np.char.add(PD.META['bearing'].astype(str), np.char.add('_', PD.META['meas'].astype(str)))
    return key[d['idx']['ta']], key[d['idx']['te']]


def vote(pred, rec):
    out = pred.copy()
    for r in np.unique(rec):
        m = rec == r
        v, c = np.unique(pred[m], return_counts=True)
        out[m] = v[np.argmax(c)]                                   # ties -> smallest label (np.unique sorted)
    return out


def decide_R(Ss, Sa, Se, d, seed, ra, re):
    known = d['known']
    rho, _ = v34.rho_source(Ss, d, seed)
    ua = np.unique(ra)
    M = v33.norm(np.stack([Sa[ra == r].mean(0) for r in ua]))
    K = K0 if len(ua) >= 2 * K0 else max(len(known) + 1, len(ua) // 2)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(M)
    cmap = dict(zip(ua, km.labels_))
    la = np.array([cmap[r] for r in ra])
    P = [Ss[d['lab'] & (d['ys'] == k)] for k in known]
    E, _ = v33.energy_matrix(Sa, la, K, P, seed)
    sub = v34.subsamples(Sa, la, K, seed)
    ot, _ = v34.match_OT(E, True)
    g, _ = v34.merge_unknown([q for q in range(K) if q not in ot], sub, rho)
    lab = lambda q: known[ot[int(q)]] if int(q) in ot else 100 + g[int(q)]
    ue = np.unique(re)
    Me = v33.norm(np.stack([Se[re == r].mean(0) for r in ue]))
    qe = dict(zip(ue, v33.nearest(Me, km.cluster_centers_)))
    pe = np.array([lab(qe[r]) for r in re], np.int64)
    return pe, len(set(g.values())), K


def job(args):
    ds, sp, seed = args
    if ds == 'cs':
        d = v33.load(sp)
    else:
        import pu_data as PD
        d = PD.load(sp)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    ra, re = records(ds, sp, d)
    assert len(ra) == len(Sa) and len(re) == len(Se)
    ev = lambda f, n: EV.evaluate_final(f, d['ye'], d['known'], d['unknown'], n)
    res, fw = v40.method_v1(Ss, Sa, Se, d, seed)
    nW = res['diag']['n_unknown_cat']
    fR, nR, KR = decide_R(Ss, Sa, Se, d, seed, ra, re)
    out = dict(ds=ds, split=sp, seed=seed, W=ev(fw, nW), Wvote=ev(vote(fw, re), nW), R=ev(fR, nR), K_R=KR,
               n_rec_adapt=len(np.unique(ra)), n_rec_eval=len(np.unique(re)))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{ds}_{sp}_s{seed}.json', 'w'), default=float)
    return ds, sp, seed


if __name__ == '__main__':
    import multiprocessing as mp
    todo = [('cs', sp, s) for sp in EV.SPL for s in range(10)] + \
           [('pu', sp, s) for sp in ('P1_folda', 'P1_foldb', 'P2_folda', 'P2_foldb') for s in range(10)]
    todo = [x for x in todo if not os.path.exists(f'{OUT}/{x[0]}_{x[1]}_s{x[2]}.json')]
    with mp.get_context('spawn').Pool(6) as p:
        for r in p.imap_unordered(job, todo):
            pass
    print('done', len(os.listdir(OUT)))
