"""Descriptive analyses on the centrifugal pump (no method change; target labels used for description only).
A. unknown-class count: estimated m (rho_s merge) vs forced k = 3 (same clusters / decision, hierarchical cut to 3 groups)
B. confusion (role level): rows true {healthy, known fault, unknown 1..3}, cols predicted {healthy, known fault, unknown}
C. data for the cluster-decision figure (log e_j, Otsu t, cluster composition) and t-SNE (x_a vs v2 representation)
Tasks 100->50 (dev) and 100->75 (confirm). Seeds 0-9 for A/B (v1 only, no training); C: C1_folda seed 0.
"""
import json, sys
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/confirm75', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import v41                                               # noqa: E402
from v41 import v33, v34, EV                             # noqa: E402
from scipy.cluster.hierarchy import linkage, fcluster    # noqa: E402
from scipy.spatial.distance import squareform           # noqa: E402

SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
OUT = '/projects/sandbox/analysis-cp'


def loader(task):
    if task == '75':
        import run75
        return run75.load75
    return v33.load


def forced3(Sa, d, info, seed, X3):
    """same clusters and known/unknown decision as method v1; unknown clusters merged into exactly 3 groups."""
    la, cent, pa = info['la'], info['cent'], info['pa']
    K = len(cent)
    sub = v34.subsamples(Sa, la, K, seed)
    U = sorted(set(int(q) for q in range(K) if pa[la == q][0] >= 100)) if len(la) else []
    pe_cl = v33.nearest(X3[2], cent)
    final = np.array([pa[la == q][0] if pa[la == q][0] < 100 else -1 for q in pe_cl])
    if len(U) == 0:
        return None
    if len(U) <= 3:
        g = {q: i for i, q in enumerate(U)}
    else:
        D = np.zeros((len(U), len(U)))
        for a in range(len(U)):
            for b in range(a + 1, len(U)):
                D[a, b] = D[b, a] = v33.energy(sub[U[a]], sub[U[b]])
        f = fcluster(linkage(squareform(D, checks=False), 'average'), t=3, criterion='maxclust')
        order = {}
        g = {q: order.setdefault(int(c), len(order)) for q, c in zip(U, f)}
    fin = np.array([final[i] if final[i] >= 0 else 100 + g[int(q)] for i, q in enumerate(pe_cl)], np.int64)
    return EV.evaluate_final(fin, d['ye'], d['known'], d['unknown'], len(set(g.values())))


def main():
    out = {}
    for task in ('50', '75'):
        L = loader(task)
        A, conf = [], np.zeros((5, 3))
        for sp in SPL:
            d = L(sp)
            X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
            for seed in range(10):
                res, final, info = v41.method_v1_full(*X3, d, seed)
                f3 = forced3(X3[1], d, info, seed, X3)
                A.append(dict(split=sp, seed=seed, m=int(info['n_unk']), clu=res['eval']['acc_unknown_clu'],
                              H=res['eval']['H'], clu_k3=None if f3 is None else f3['acc_unknown_clu'],
                              m_k3=None if f3 is None else f3['n_unknown_cat']))
                pr = np.where(final == 0, 0, np.where(final == 1, 1, 2))
                for t in range(5):
                    for p in range(3):
                        conf[t, p] += np.sum((d['ye'] == t) & (pr == p))
                if sp == 'C1_folda' and seed == 0:
                    e = np.array(res['diag']['e'])
                    t_, _, _ = v34.otsu_split(e)
                    out[f'{task}_decision'] = dict(log_e=np.log(e).tolist(), t=float(t_), vmap=res['diag']['vmap'],
                                                   group=res['diag']['group'], composition=res['diag']['composition'])
        out[f'{task}_count'] = A
        out[f'{task}_confusion_v1'] = (conf / conf.sum(1, keepdims=True)).tolist()
        m = np.array([a['m'] for a in A])
        c3 = [a['clu_k3'] for a in A if a['clu_k3'] is not None]
        print(task, 'm distribution', dict(zip(*np.unique(m, return_counts=True))), 'clu(rho)', round(np.mean([a['clu'] for a in A]), 3),
              'clu(k=3)', round(np.mean(c3), 3), len(c3), flush=True)
    json.dump(out, open(f'{OUT}/analysis.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o))


if __name__ == '__main__':
    main()
