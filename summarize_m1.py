import json, glob, numpy as np
from scipy.stats import spearmanr
R = [json.load(open(f)) for f in glob.glob('/projects/sandbox/m1/runs/*.json')]; assert len(R) == 162
units = sorted(set(o['unit'] for o in R))
DS = {'pump': '100to', 'motor': '2000to', 'gearM': 'g3000to', 'hust': 'h40to', 'gearH': 'mcc5H'}
idx = {k: [i for i, u in enumerate(units) if u.startswith(p)] for k, p in DS.items()}
U = lambda f: np.array([np.nanmean([f(o) for o in R if o['unit'] == u]) for u in units])
I = np.random.default_rng(0).integers(0, len(units), (10000, len(units)))
def ci(d):
    d = d[np.isfinite(d)] if False else d
    return d.mean(), np.percentile(d[I].mean(1), 2.5), np.percentile(d[I].mean(1), 97.5)
V = lambda lo, hi: '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
L = []
VARS = ['A_energy', 'A_mmd', 'A_ccos', 'A_sw1', 'B_mmd', 'B_ccos', 'B_sw1']
for m, lab in (('H', 'H'), ('acc_unknown_clu', 'clu'), ('acc_known', 'acc_k'), ('rec_unknown', 'rec_u')):
    L.append(f'== {lab} (dataset means; pooled 54 units)')
    for v in VARS:
        x = U(lambda o: o['var'][v][m])
        L.append(f'  {v:9s} ' + ' '.join(f'{k} {x[i].mean():.3f}' for k, i in idx.items()) + f' | all {x.mean():.3f}')
L.append('== K_hat (true 3): mean / mean|K-3|')
for v in VARS:
    k = U(lambda o: o['var'][v]['n_unknown_cat'])
    e = U(lambda o: abs(o['var'][v]['n_unknown_cat'] - 3))
    L.append(f'  {v:9s} ' + ' '.join(f'{kk} {k[i].mean():.2f}/{e[i].mean():.2f}' for kk, i in idx.items()) + f' | all {k.mean():.2f}/{e.mean():.2f}')
L.append('== variant - energy (pooled 54 units, bootstrap)')
for v in VARS[1:]:
    for m in ('H', 'acc_unknown_clu'):
        d = U(lambda o: o['var'][v][m]) - U(lambda o: o['var']['A_energy'][m]); mu, lo, hi = ci(d)
        L.append(f'  {v} {m}: {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] {V(lo, hi)}  ' + ' '.join(f'{k} {d[i].mean():+.3f}' for k, i in idx.items()))
    d = U(lambda o: abs(o['var'][v]['n_unknown_cat'] - 3)) - U(lambda o: abs(o['var']['A_energy']['n_unknown_cat'] - 3)); mu, lo, hi = ci(d)
    L.append(f'  {v} |K-3|: {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]')
L.append('== C: rho_s transfer (per run)')
Rc = np.array([np.mean(list(o['C']['R_c'].values())) for o in R]); Rmax = np.array([max(o['C']['R_c'].values()) for o in R])
Rk = np.array([np.mean(list(o['C']['R_known'].values())) for o in R]); Ri = np.array([o['C']['R_inter'] for o in R])
Kh = np.array([o['C']['K_hat'] for o in R]); ds = np.array([next(k for k, p in DS.items() if o['unit'].startswith(p)) for o in R])
allRc = np.array([v for o in R for v in o['C']['R_c'].values()])
L.append(f'  R_c all classes: mean {allRc.mean():.2f} median {np.median(allRc):.2f} q10/q90 {np.percentile(allRc, 10):.2f}/{np.percentile(allRc, 90):.2f}  share>1 {np.mean(allRc > 1):.2f}')
for k in DS:
    m_ = ds == k
    sp = np.mean([s for o, mm in zip(R, m_) if mm for s in o['C']['spread'].values()])
    L.append(f'  {k:5s} R_c {Rc[m_].mean():.2f}  R_known {Rk[m_].mean():.2f}  R_inter {Ri[m_].mean():.2f}  K_hat {Kh[m_].mean():.2f} '
             f'over {np.mean(Kh[m_] > 3):.2f} under {np.mean(Kh[m_] < 3):.2f} exact {np.mean(Kh[m_] == 3):.2f}  groups/true class {sp:.2f}')
L.append(f'  Spearman(mean R_c, K_hat-3) {spearmanr(Rc, Kh - 3)[0]:+.2f}  (R_inter, K_hat-3) {spearmanr(Ri, Kh - 3)[0]:+.2f}  (R_known, R_c) {spearmanr(Rk, Rc)[0]:+.2f}')
ideal = (Rmax < 1) & (Ri > 1)
L.append(f'  ideal condition max R_c < 1 < R_inter: {ideal.mean():.2f} of runs; K_hat==3 when ideal {np.mean(Kh[ideal] == 3) if ideal.any() else float("nan"):.2f}, when not {np.mean(Kh[~ideal] == 3):.2f}')
L.append(f'  R_inter > 1 share {np.mean(Ri > 1):.2f}; under-split runs with R_inter<1: {np.mean(Ri[Kh < 3] < 1) if (Kh < 3).any() else float("nan"):.2f}')
open('summary_m1.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
