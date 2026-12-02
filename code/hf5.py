"""Label-free decision of WHICH 2-means sub-cluster (inside accepted-as-healthy T_adapt windows) is novel, and whether the
split follows recordings. Rules (no target labels):
  centre : sub-cluster farther (cosine) from the labelled-source healthy centre
  knnlab : sub-cluster whose windows have fewer labelled-healthy windows among their 20 nearest source windows
           (source pool = labelled + unlabelled source windows; unlabelled source contains novel classes of other installations)
Recording consistency: share of T_adapt recordings whose accepted windows fall >= 90 % into one sub-cluster."""
import numpy as np, os, types
H3 = types.ModuleType('H3')
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hf3.py')).read().split('\nrows = []')[0], H3.__dict__)
KNOWN = [0, 1]; lines = []
for sn in ['E0p', 'HC_all', 'HC_scaleinv', 'E0p+HC_all']:
    res = []
    for sp in H3.SPLITS:
        D = H3.build(sp, sn)
        FL, yl = D['S'][D['lab']], D['ys'][D['lab']]
        mu = H3.l2n(np.vstack([FL[yl == c].mean(0) for c in KNOWN]))
        sa = D['A'] @ mu.T; aa, s_a = sa.argmax(1), sa.max(1); t = H3.otsu(s_a)
        m = (s_a >= t) & (aa == 0); A = D['A'][m]; y = D['ya'][m]; rec = D['ra'][m]; imp = D['cls'].index('impeller')
        C = H3.kmeans(A, 2); lab = ((A[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        far_c = int(np.argmin(C @ mu[0]))
        sim = A @ D['S'].T; nn = np.argsort(-sim, 1)[:, :20]
        islabH = D['lab'] & (D['ys'] == 0)
        dens = np.array([islabH[nn[lab == j]].mean() for j in (0, 1)]); far_k = int(np.argmin(dens))
        truth = int(np.argmax([(y[lab == j] == imp).mean() if (lab == j).any() else 0 for j in (0, 1)]))
        purity = max(((lab == truth) == (y == imp)).mean(), 0)
        cons = np.mean([max((lab[rec == r] == 0).mean(), (lab[rec == r] == 1).mean()) >= 0.9 for r in np.unique(rec)])
        res.append((sp, round(float(purity), 2), far_c == truth, far_k == truth, round(float(cons), 2), len(np.unique(rec))))
    line = f'{sn:12s} ' + '; '.join(f'{a}: purity {b}, centre-rule {"ok" if c else "WRONG"}, knn-rule {"ok" if d else "WRONG"}, rec-consistent {e} of {f} recs'
                                   for a, b, c, d, e, f in res)
    print(line); lines.append(line)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'subsplit.txt'), 'w').write('\n'.join(lines) + '\n')
