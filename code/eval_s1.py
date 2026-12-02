# EXPLORATORY. Common evaluation of E0', V1, V2, V3 (and the e0chk trainer check) with the same code as
# .work/diag-explore (offline_rules.otsu / metrics / kmeans_rej; rep_metrics copied from diag_report.py).
# Rule "otsu": s = max cos to the known centres (L2-normalised mean of labelled source features) in the given space;
#   t = Otsu on T_adapt scores; accepted -> arg-max centre, rejected -> k-means (k = 3) fitted on rejected T_adapt windows.
# Rule "slot" (head space only): same gate, rejected -> nearest unknown ETF vector (E4's native rule).
# usage: python eval_s1.py  -> ../results/eval.csv, ../results/eval_rep.csv, summary on stdout
import sys, os, json, csv
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import numpy as np
import da_common as DC
import kr_modules as KR
from offline_rules import otsu, metrics, kmeans_rej
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.cluster import KMeans
l2n = DC.l2n
KN = [0, 1]
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
RUNS = f'{here}/../runs'
ETF = DC.make_etf(5, 128, 0).astype(np.float64)


def rep_metrics(F_src, y_src, lab, inst, F_ad, y_ad, F_ev, y_ev):     # copied from diag_report.py (subset)
    Fs, Fa, Fe = l2n(F_src), l2n(F_ad), l2n(F_ev)
    FL, yl = Fs[lab], y_src[lab]
    def knn(Q, R, yr, k=10):
        idx = np.argsort(-(Q @ R.T), 1)[:, :k]
        return np.array([np.bincount(yr[i], minlength=2).argmax() for i in idx])
    r = {}
    kA, kE = np.isin(y_ad, KN), np.isin(y_ev, KN)
    r['knn_acc_Tadapt_known'] = float((knn(Fa[kA], FL, yl) == y_ad[kA]).mean())
    mu = DC.class_centers(FL, yl, 2)
    sa, _ = DC.gate_scores(Fa, mu); se, _ = DC.gate_scores(Fe, mu)
    r['auroc_maxcos_Tadapt'] = float(roc_auc_score(kA, sa)); r['auroc_maxcos_Teval'] = float(roc_auc_score(kE, se))
    Uu = ~kA
    r['Tadapt_unk_kmeans3_NMI'] = float(nmi(y_ad[Uu], KMeans(3, n_init=10, random_state=0).fit_predict(Fa[Uu])))
    r['cos_src_vs_Tadapt_centre'] = float(np.mean([l2n(FL[yl == c].mean(0)) @ l2n(Fa[y_ad == c].mean(0)) for c in KN]))
    # score medians per T_adapt class (impeller etc.)
    for c in range(5):
        r[f'ad_s_med_class{c}'] = float(np.median(sa[y_ad == c]))
    return r


def evaluate(D, space, rules=('otsu',)):
    lab = D['lab_src']
    Fs, Fa, Fe = (D[f'{space}_src'], D[f'{space}_ad'], D[f'{space}_ev'])
    FL, yl = l2n(Fs[lab]), D['y_src'][lab]
    Fa, Fe = l2n(Fa), l2n(Fe)
    ya, ye, ra = D['y_ad'], D['y_ev'], D['rec_ad']
    mu = DC.class_centers(FL, yl, 2)
    s_a, _ = DC.gate_scores(Fa, mu); s_e, arg_e = DC.gate_scores(Fe, mu)
    t = otsu(s_a)
    rej_ad, rej_ev = s_a < t, s_e < t
    out = []
    for rule in rules:
        raw = arg_e.copy()
        if rej_ev.any():
            if rule == 'otsu':
                lk, _ = kmeans_rej(Fa[rej_ad], Fe[rej_ev])
                lk = np.zeros(rej_ev.sum(), int) if lk is None else lk
            else:
                lk = (Fe[rej_ev] @ ETF[2:].T).argmax(1)
            raw[rej_ev] = 2 + lk
        m = metrics(ye, raw, ra, ya, rej_ad)
        m['true_known_share_ad'] = float(np.isin(ya, KN).mean())
        op = KR.openset_metrics(ye, raw, KN)
        m.update({k: v for k, v in op.items() if k.startswith('unk_recall_class')})
        m.update(space=space, rule=rule, thr=t)
        out.append(m)
    return out, rep_metrics(Fs, D['y_src'], lab, D['inst_src'], D[f'{space}_ad'], ya, D[f'{space}_ev'], ye)


def load(method, s):
    if method == 'E0p':
        z = dict(np.load(f'/projects/sandbox/.work/diag-explore/feats/E0p_{s}.npz', allow_pickle=True))
        return z
    p = f'{RUNS}/{method}_{s}.npz'
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


rows, reps = [], []
for s in SPLITS:
    for method in ('E0p', 'v1', 'v1ce', 'v2', 'v3', 'e0chk'):
        D = load(method, s)
        if D is None:
            continue
        if method == 'E0p':
            m = metrics(D['y_ev'], np.asarray(D['raw_V_native']), D['rec_ad'], D['y_ad'], None)
            m.update({k: v for k, v in KR.openset_metrics(D['y_ev'], np.asarray(D['raw_V_native']), KN).items() if k.startswith('unk_recall_class')})
            m.update(space='F', rule='native', thr=None, split=s, method=method); rows.append(m)
        spaces = ['F'] + (['Z'] if 'Z_src' in D else [])
        for sp in spaces:
            r, rep = evaluate(D, sp, ('otsu', 'slot') if sp == 'Z' else ('otsu',))
            for x in r:
                x.update(split=s, method=method); rows.append(x)
            rep.update(split=s, method=method, space=sp); reps.append(rep)

os.makedirs(f'{here}/../results', exist_ok=True)
cols = ['method', 'space', 'rule', 'split', 'KNO', 'UNK', 'H', 'unk_cluster_acc', 'NMI', 'accept', 'true_known_share', 'ad_accept',
        'misrouted_ad_recs', 'n_ad_recs', 'thr'] + [f'unk_recall_class{c}' for c in (2, 3, 4)] + ['misrouted_list']
with open(f'{here}/../results/eval.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in rows]
rcols = ['method', 'space', 'split'] + [k for k in reps[0] if k not in ('method', 'space', 'split')]
with open(f'{here}/../results/eval_rep.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, rcols); w.writeheader(); [w.writerow(r) for r in reps]

print(f'{"method/space/rule":22s} n  KNO   UNK   H     ucAcc NMI   acc-true(Tev) acc-true(Tad) misrec  H/split')
for key in dict.fromkeys((r['method'], r['space'], r['rule']) for r in rows):
    R = [r for r in rows if (r['method'], r['space'], r['rule']) == key]
    mn = lambda k: np.nanmean([float(r[k]) for r in R])
    tad = np.nanmean([r['ad_accept'] - r['true_known_share_ad'] if 'true_known_share_ad' in r else np.nan for r in R])
    print(f'{"/".join(key):22s} {len(R)} {mn("KNO"):.3f} {mn("UNK"):.3f} {mn("H"):.3f} {mn("unk_cluster_acc"):.3f} {mn("NMI"):.3f} '
          f'{mn("accept") - mn("true_known_share"):+.3f}  {tad:+.3f}  {np.nansum([r["misrouted_ad_recs"] for r in R]):.0f}/{sum(r["n_ad_recs"] for r in R)} '
          f' {[round(r["H"], 3) for r in R]}  unk-rec by class 2/3/4: {[round(mn(f"unk_recall_class{c}"), 2) for c in (2, 3, 4)]}')
print()
for key in dict.fromkeys((r['method'], r['space']) for r in reps):
    R = [r for r in reps if (r['method'], r['space']) == key]
    print('/'.join(key), {k: round(float(np.mean([r[k] for r in R])), 3) for k in R[0] if k not in ('method', 'space', 'split')},
          'AUROC/split', [round(r['auroc_maxcos_Tadapt'], 2) for r in R])
