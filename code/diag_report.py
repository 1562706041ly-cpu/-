# EXPLORATORY. Task D tables: E4 refresh trajectories (real splits) and E0' vs E2 representation comparison.
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import numpy as np
import da_common as DC
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.cluster import KMeans
l2n = DC.l2n
KN = [0, 1]
out = {}

# ---------------- D1: E4 refresh trajectories
for s in ['C1_f1', 'C2_f3']:
    z = np.load(f'{here}/../etf/e4_{s}.npz', allow_pickle=True)
    n_src, n_lab = int(z['n_src']), int(z['n_lab'])
    gidx = z['gidx']
    y_all = np.concatenate([z['y_src'], z['y_ad']])
    y_pos = y_all[gidx]
    is_ad = gidx >= n_src
    is_unl = np.arange(len(gidx)) >= n_lab
    print(f'\n===== E4 {s}: refresh trajectory (weak-view score s_w; groups after strong-view check) =====')
    print('step | t_hi  t_lo | Tad known s_w q10/50/90 | Tad unk s_w q10/50/90 | AUROC_Tad | Tad routed K/U/unc (n) | K-group class mix (Tad) | U-group class mix (Tad) | src-unl K/U (n) prec_K')
    traj = []
    for i in range(int(z['n_refresh'])):
        sw, grp, th, tl = z[f'r{i}_s_w'], z[f'r{i}_grp'], float(z[f'r{i}_t_hi']), float(z[f'r{i}_t_lo'])
        A = is_ad
        kA, uA = A & np.isin(y_pos, KN), A & ~np.isin(y_pos, KN)
        q = lambda m: np.percentile(sw[m], [10, 50, 90]).round(3).tolist()
        mix = lambda m: {int(c): int((y_pos[m] == c).sum()) for c in range(5) if (y_pos[m] == c).any()}
        S = is_unl & ~is_ad
        precK = float(np.isin(y_pos[S & (grp == 0)], KN).mean()) if (S & (grp == 0)).any() else float('nan')
        row = dict(step=300 + 100 * i, t_hi=th, t_lo=tl, adK=q(kA), adU=q(uA), auroc=float(roc_auc_score(np.isin(y_pos[A], KN), sw[A])),
                   ad_routed=[int((A & (grp == g)).sum()) for g in (0, 1, 2)], mixK=mix(A & (grp == 0)), mixU=mix(A & (grp == 1)),
                   src_routed=[int((S & (grp == g)).sum()) for g in (0, 1, 2)], src_precK=precK,
                   frac_adU_above_thi=float((sw[uA] >= th).mean()), frac_adK_above_thi=float((sw[kA] >= th).mean()))
        traj.append(row)
        print(f"{row['step']:4d} | {th:.3f} {tl:.3f} | {row['adK']} | {row['adU']} | {row['auroc']:.3f} | {row['ad_routed']} | {row['mixK']} | {row['mixU']} | {row['src_routed']} {precK:.2f}"
              f" | Tad unk>=t_hi {row['frac_adU_above_thi']:.2f}, Tad known>=t_hi {row['frac_adK_above_thi']:.2f}")
    # final
    raw = z['raw_rule_nearest_slot']; ye = z['y_ev']
    cm = np.zeros((5, 5), int)
    for c in range(5):
        for k in range(5):
            cm[c, k] = int(((ye == c) & (raw == k)).sum())
    s_e, _ = DC.gate_scores(z['z_ev'], z['mu'])
    print('final t_guard(t_hi)=%.3f t_lo=%.3f; cal q05/50/95' % (float(z['t_hi']), float(z['t_lo'])), np.percentile(z['cal_scores'], [5, 50, 95]).round(3).tolist())
    for c in range(5):
        print(f'  T_eval class {c}: final score q10/50/90', np.percentile(s_e[ye == c], [10, 50, 90]).round(3).tolist())
    print('final T_eval confusion rows=true 0..4, cols=pred known0, known1, slot2, slot3, slot4\n', cm)
    out[f'e4_{s}'] = dict(traj=traj, confusion=cm.tolist(), t_hi=float(z['t_hi']), cal_q=np.percentile(z['cal_scores'], [5, 50, 95]).tolist())

# ---------------- D2: representation comparison E0' (64-d encoder, standardised) vs E2 (128-d ETF-head z)
def rep_metrics(F_src, y_src, lab, inst, F_ad, y_ad, F_ev, y_ev):
    Fs, Fa, Fe = l2n(F_src), l2n(F_ad), l2n(F_ev)
    FL, yl, gl = Fs[lab], y_src[lab], inst[lab]
    def knn(Q, R, yr, k=10):
        S = Q @ R.T
        idx = np.argsort(-S, 1)[:, :k]
        return np.array([np.bincount(yr[i], minlength=2).argmax() for i in idx])
    r = {}
    kA = np.isin(y_ad, KN); kE = np.isin(y_ev, KN)
    r['knn_acc_Tadapt_known'] = float((knn(Fa[kA], FL, yl) == y_ad[kA]).mean())
    r['knn_acc_Teval_known'] = float((knn(Fe[kE], FL, yl) == y_ev[kE]).mean())
    # source unlabelled known windows, references restricted to OTHER installations (cross-installation)
    U = (~lab) & np.isin(y_src, KN)
    acc = []
    for g in np.unique(inst[U]):
        m = U & (inst == g); ref = gl != g
        acc.append((knn(Fs[m], FL[ref], yl[ref]) == y_src[m]))
    r['knn_acc_src_unl_known_LOIO'] = float(np.concatenate(acc).mean())
    mu = DC.class_centers(FL, yl, 2)
    sa, _ = DC.gate_scores(Fa, mu); se, _ = DC.gate_scores(Fe, mu)
    r['auroc_maxcos_Tadapt'] = float(roc_auc_score(kA, sa)); r['auroc_maxcos_Teval'] = float(roc_auc_score(kE, se))
    # kNN within T_adapt (leave-one-out), known vs unknown separability that does not depend on source centres
    S = Fa @ Fa.T; np.fill_diagonal(S, -9)
    nb = np.argsort(-S, 1)[:, :10]
    r['Tadapt_knn10_same_known_status'] = float((kA[nb] == kA[:, None]).mean())
    # unknown windows of T_adapt: kNN purity of class (oracle subset) and k-means(3) NMI
    Uu = ~kA
    Su = Fa[Uu] @ Fa[Uu].T; np.fill_diagonal(Su, -9)
    nbu = np.argsort(-Su, 1)[:, :10]
    r['Tadapt_unk_knn10_class_purity'] = float((y_ad[Uu][nbu] == y_ad[Uu][:, None]).mean())
    r['Tadapt_unk_kmeans3_NMI'] = float(nmi(y_ad[Uu], KMeans(3, n_init=10, random_state=0).fit_predict(Fa[Uu])))
    # T_adapt known windows: class centre shift relative to source (cosine between target and source class means)
    r['cos_src_vs_Tadapt_centre'] = [float(l2n(FL[yl == c].mean(0)) @ l2n(Fa[y_ad == c].mean(0))) for c in KN]
    return r

rows = {}
for s in ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']:
    a = np.load(f'{here}/../feats/E0p_{s}.npz', allow_pickle=True)
    b = np.load(f'{here}/../etf/e2_{s}.npz', allow_pickle=True)
    assert (a['y_ad'] == b['y_ad']).all() and (a['y_ev'] == b['y_ev']).all() and (a['lab_src'] == b['lab_src']).all()
    rows[s] = dict(E0p=rep_metrics(a['F_src'], a['y_src'], a['lab_src'], a['inst_src'], a['F_ad'], a['y_ad'], a['F_ev'], a['y_ev']),
                   E2=rep_metrics(b['z_src'], b['y_src'], b['lab_src'], b['inst_src'], b['z_ad'], b['y_ad'], b['z_ev'], b['y_ev']))
    if os.path.exists(f'{here}/../etf/e4_{s}.npz'):
        c = np.load(f'{here}/../etf/e4_{s}.npz', allow_pickle=True)
        rows[s]['E4'] = rep_metrics(c['z_src'], c['y_src'], c['lab_src'], c['inst_src'], c['z_ad'], c['y_ad'], c['z_ev'], c['y_ev'])
keys = list(rows['C1_f1']['E0p'].keys())
print('\n===== representation: E0\' vs E2 (vs E4 where run); split values and mean =====')
for k in keys:
    for m in ('E0p', 'E2', 'E4'):
        vals = [rows[s][m][k] for s in rows if m in rows[s]]
        if k == 'cos_src_vs_Tadapt_centre':
            vals = [round(float(np.mean(v)), 3) for v in vals]
        print(f'{k:32s} {m:4s} mean={np.mean(vals):.3f}  per split={[round(v, 3) for v in vals]}')
out['representation'] = rows
json.dump(out, open(f'{here}/../results/diag_D.json', 'w'), indent=1, default=float)
