"""Two cheap label-free rules suggested by the papers, on frozen features (no training):
 (1) OMEGA-style per-class threshold: Otsu on T_adapt scores separately for windows assigned to each known class.
 (2) Wang-style secondary screening: inside T_adapt windows accepted as 'healthy', split with 2-means and report how well
     the split separates impeller from healthy (diagnostic only: purity uses labels)."""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import types
H3 = types.ModuleType('H3')   # reuse the helper part of hf3.py (everything before its main loop)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hf3.py')).read().split('\nrows = []')[0], H3.__dict__)
KNOWN = [0, 1]
out = []
for sn in ['E0p', 'HC_all', 'E0p+HC_all', 'E0p+HC_time']:
    Hs, IR, MIS, SPL = [], [], [], []
    for sp in H3.SPLITS:
        D = H3.build(sp, sn)
        FL, yl = D['S'][D['lab']], D['ys'][D['lab']]
        mu = H3.l2n(np.vstack([FL[yl == c].mean(0) for c in KNOWN]))
        sa, se = D['A'] @ mu.T, D['E'] @ mu.T
        aa, ae = sa.argmax(1), se.argmax(1); s_a, s_e = sa.max(1), se.max(1)
        t = {c: H3.otsu(s_a[aa == c]) if (aa == c).sum() > 10 else H3.otsu(s_a) for c in KNOWN}
        rej_e = s_e < np.array([t[c] for c in ae]); rej_a = s_a < np.array([t[c] for c in aa])
        ye, ya = D['ye'], D['ya']; knw = np.isin(ye, KNOWN); imp = D['cls'].index('impeller')
        KNO = float(((ae == ye) & ~rej_e)[knw].mean()); UNK = float(rej_e[~knw].mean())
        Hs.append(H3.hmean(KNO, UNK)); IR.append(rej_e[ye == imp].mean())
        bad = 0
        for r in np.unique(D['ra']):
            m = D['ra'] == r; bad += int((rej_a[m].mean() > 0.5) != (not np.isin(ya[m][0], KNOWN)))
        MIS.append(bad)
        # (2) secondary screening inside accepted-as-healthy T_adapt windows
        m = (~rej_a) & (aa == 0)
        A = D['A'][m]; y = ya[m]
        if m.sum() > 10 and (y == imp).any():
            C = H3.kmeans(A, 2); lab = ((A[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            far = int(np.argmin(C @ mu[0]))      # sub-cluster farther from the source healthy centre
            frac_imp_far = float((lab[y == imp] == far).mean()); frac_h_far = float((lab[y == 0] == far).mean())
            SPL.append((sp, int((y == imp).sum()), int((y == 0).sum()), round(frac_imp_far, 2), round(frac_h_far, 2)))
    line = (f'{sn:14s} per-class Otsu: H={np.mean(Hs):.3f} [{", ".join(f"{h:.2f}" for h in Hs)}] imp_recall={np.mean(IR):.3f} misrouted={sum(MIS)}'
            f'\n               2-means inside accepted-healthy (split, n_imp, n_healthy, frac imp in far cluster, frac healthy in far cluster): {SPL}')
    print(line); out.append(line)
open(os.path.join(os.path.dirname(__file__), 'out', 'paper_rules.txt'), 'w').write('\n'.join(out) + '\n')
