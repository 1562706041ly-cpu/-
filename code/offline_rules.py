# EXPLORATORY. Offline open-set decision rules on frozen features (task B).
# Fitting uses: labelled source windows (labels), source installations (LOIO calibration), T_adapt windows and
# T_adapt recording ids (no labels). T_adapt labels are used only for diagnostics (misrouted records, AUROC).
# T_eval: evaluation only; record-level T_eval decisions use T_eval recording ids (EXTRA INFORMATION).
# usage: python offline_rules.py E0p|e2   -> ../results/rules_<feat>.csv/.json
import sys, os, json
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import numpy as np
import da_common as DC
import kr_modules as KR
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score

KNOWN = [0, 1]
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
Q = 0.05                     # E4 gate t_guard = t_hi = 5 % quantile of LOIO calibration scores
l2n = DC.l2n


def load(kind, s):
    if kind == 'E0p':
        z = np.load(f'{here}/../feats/E0p_{s}.npz', allow_pickle=True)
        c, f = s.split('_f')
        fg = np.load(f'{here}/runs_paderborn/X_E0p_{c}_f{f}_seed0/feat_gcd_PADERBORN_seed0.npz')
        n_ad = len(z['y_ad'])
        assert (fg['yu'][-n_ad:] == z['y_ad']).all()
        D = dict(F_src=z['F_src'], y_src=z['y_src'], lab=z['lab_src'], inst=z['inst_src'], F_ad=z['F_ad'], y_ad=z['y_ad'],
                 rec_ad=z['rec_ad'], F_ev=z['F_ev'], y_ev=z['y_ev'], rec_ev=z['rec_ev'],
                 native_ev=z['raw_V_native'], native_ad=fg['pu'][-n_ad:])
        assert (z['yv_native'] == z['y_ev']).all()
    else:
        z = np.load(f'{here}/../etf/{kind}_{s}.npz', allow_pickle=True)
        D = dict(F_src=z['z_src'], y_src=z['y_src'], lab=z['lab_src'], inst=z['inst_src'], F_ad=z['z_ad'], y_ad=z['y_ad'],
                 rec_ad=z['rec_ad'], F_ev=z['z_ev'], y_ev=z['y_ev'], rec_ev=z['rec_ev'])
        key = 'raw_rule_nearest_slot' if kind == 'e4' else 'raw_rule_kmeans'
        D['native_ev'] = z[key]
        D['native_ad'] = None
    return D


# ------------------------------------------------------------------ helpers
def rec_median(score, rec):
    keys = np.unique(rec)
    return keys, np.array([np.median(score[rec == k]) for k in keys])


def broadcast(keys, val, rec):
    m = dict(zip(keys, val))
    return np.array([m[r] for r in rec])


def otsu(x, nbins=256):
    x = np.asarray(x, float)
    if len(np.unique(x)) < 2:
        return float(x.mean())
    if len(x) < 40:           # few points (record level): exact search over midpoints
        xs = np.sort(x); best, tb = -1, xs[0]
        for i in range(1, len(xs)):
            a, b = xs[:i], xs[i:]
            v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
            if v > best:
                best, tb = v, 0.5 * (xs[i - 1] + xs[i])
        return float(tb)
    h, e = np.histogram(x, nbins); c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    v = w0 * w1 * (m0 - m1) ** 2
    return float(e[1:][np.argmax(v)])


def _norm_pdf(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


def gmm2(x, prior=None, lam=1.0, iters=300):
    """2-component 1-D Gaussian mixture by EM. Component 1 = 'known' (higher mean).
    prior: source LOIO calibration scores; they are added to the known component's M-step as pseudo-observations with
    total weight lam * len(x) (so the prior is as strong as the target data). Returns dict with threshold
    (posterior(known) = 0.5 crossing between the means), weights, means, sds, and degeneracy diagnostics."""
    x = np.asarray(x, float); n = len(x)
    m = np.array([np.quantile(x, 0.25), np.quantile(x, 0.75)]); v = np.array([x.var(), x.var()]) / 4 + 1e-6; w = np.array([.5, .5])
    if prior is not None:
        p = np.asarray(prior, float); wp = lam * n / len(p)
    for _ in range(iters):
        l = np.stack([w[k] * _norm_pdf(x, m[k], v[k]) for k in range(2)], 1) + 1e-300
        r = l / l.sum(1, keepdims=True)
        nk = r.sum(0)
        w_new = nk / n
        m_new, v_new = m.copy(), v.copy()
        for k in range(2):
            if prior is not None and k == 1:
                sw = nk[1] + wp * len(p)
                m_new[1] = (np.sum(r[:, 1] * x) + wp * p.sum()) / sw
                v_new[1] = (np.sum(r[:, 1] * (x - m_new[1]) ** 2) + wp * np.sum((p - m_new[1]) ** 2)) / sw + 1e-6
            else:
                m_new[k] = np.sum(r[:, k] * x) / max(nk[k], 1e-12)
                v_new[k] = np.sum(r[:, k] * (x - m_new[k]) ** 2) / max(nk[k], 1e-12) + 1e-6
        v_new = np.maximum(v_new, 1e-6 * max(x.var(), 1e-12) + 1e-8)
        done = np.allclose(m_new, m, atol=1e-9) and np.allclose(v_new, v, rtol=1e-7)
        m, v, w = m_new, v_new, w_new
        if done:
            break
    if m[0] > m[1]:
        m, v, w = m[::-1].copy(), v[::-1].copy(), w[::-1].copy()
    grid = np.linspace(m[0], m[1], 2001)
    post = w[1] * _norm_pdf(grid, m[1], v[1]) / (w[0] * _norm_pdf(grid, m[0], v[0]) + w[1] * _norm_pdf(grid, m[1], v[1]) + 1e-300)
    i = np.argmax(post >= 0.5) if (post >= 0.5).any() else len(grid) - 1
    thr = float(grid[i])
    D_ash = float(np.sqrt(2) * abs(m[1] - m[0]) / np.sqrt(v[0] + v[1]))
    ll2 = np.log(np.stack([w[k] * _norm_pdf(x, m[k], v[k]) for k in range(2)], 1).sum(1) + 1e-300).sum()
    ll1 = np.log(_norm_pdf(x, x.mean(), x.var() + 1e-12) + 1e-300).sum()
    bic1, bic2 = -2 * ll1 + 2 * np.log(n), -2 * ll2 + 5 * np.log(n)
    return dict(thr=thr, w=w.tolist(), m=m.tolist(), sd=np.sqrt(v).tolist(), ashman_D=D_ash, bic1=float(bic1), bic2=float(bic2))


def degenerate(x):
    """Unimodality / degeneracy check on the target scores (no labels, no prior): degenerate when the 1-component
    model has the lower BIC, or the 2-component fit has a weight < 0.05, or Ashman's D < 2."""
    g = gmm2(x)
    deg = (g['bic1'] <= g['bic2']) or (min(g['w']) < 0.05) or (g['ashman_D'] < 2.0)
    return bool(deg), g


def kmeans_rej(F_ad_rej, F_ev_rej):
    lab, info = DC.kmeans_unknown(F_ad_rej, F_ev_rej, k=3, seed=0)
    if info['status'] != 'ok':
        return None, None
    return lab, np.asarray(info['centers'])


def majority(v, rec):
    out = v.copy()
    for r in np.unique(rec):
        m = rec == r
        out[m] = np.bincount(v[m]).argmax()
    return out


def ss_kmeans_units(U, wU, FL, yl, k_unk=3, restarts=20, seed=0, iters=100):
    """Seeded/constrained k-means (squared Euclidean on L2-normalised features). Labelled windows FL are fixed to their
    class cluster (0, 1); units U (windows, or recording means = must-link blocks) with weights wU are assigned freely
    to 2 + k_unk clusters. All centres (incl. known) are weighted means of their members. Best of `restarts` by inertia."""
    rng = np.random.default_rng(seed)
    best = None
    K = 2 + k_unk
    for _ in range(restarts):
        C = np.vstack([FL[yl == c].mean(0) for c in (0, 1)] + [U[i] for i in rng.choice(len(U), k_unk, replace=False)])
        for _ in range(iters):
            a = ((U[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C2 = C.copy()
            for j in range(K):
                num = (wU[a == j, None] * U[a == j]).sum(0); den = wU[a == j].sum()
                if j < 2:
                    num = num + FL[yl == j].sum(0); den = den + (yl == j).sum()
                if den > 0:
                    C2[j] = num / den
            if np.allclose(C2, C):
                break
            C = C2
        a = ((U[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        inert = float((wU * ((U - C[a]) ** 2).sum(1)).sum() + sum(((FL[yl == j] - C[j]) ** 2).sum() for j in (0, 1)))
        if best is None or inert < best[0]:
            best = (inert, C, a)
    return best[1], best[2]


def metrics(y, raw, rec_ad, y_ad, ad_unknown):
    op = KR.openset_metrics(y, raw, KNOWN)
    m2 = DC.cluster_acc(y, raw, KNOWN, True)[0]
    out = dict(KNO=op['known_acc'], UNK=op['unk_recall'], H=op['H'], known_false_unk=op['known_false_unk'],
               unk_cluster_acc=m2['new'], NMI=m2['nmi'], accept=float((raw < 2).mean()), true_known_share=float(np.isin(y, KNOWN).mean()))
    # misrouted T_adapt recordings: record decision (majority of window decisions) vs truth (known class or not)
    if ad_unknown is not None:
        bad = 0; keys = np.unique(rec_ad); lst = []
        for r in keys:
            m = rec_ad == r
            dec_unk = ad_unknown[m].mean() > 0.5
            if dec_unk != (not np.isin(y_ad[m][0], KNOWN)):
                bad += 1; lst.append(f'{r}->{"U" if dec_unk else "K"}')
        out['misrouted_ad_recs'] = bad; out['misrouted_list'] = ';'.join(lst); out['n_ad_recs'] = len(keys)
        out['ad_accept'] = float(1 - ad_unknown.mean())
    else:
        out['misrouted_ad_recs'] = np.nan; out['n_ad_recs'] = len(np.unique(rec_ad)); out['ad_accept'] = np.nan
    return out


def run_split(kind, s):
    D = load(kind, s)
    L = D['lab']
    FL, yl, gl = l2n(D['F_src'][L]), D['y_src'][L], D['inst'][L]
    Fa, Fe = l2n(D['F_ad']), l2n(D['F_ev'])
    ya, ye, ra, re_ = D['y_ad'], D['y_ev'], D['rec_ad'], D['rec_ev']
    mu = DC.class_centers(FL, yl, 2)
    cal = DC.loio_calibrate(FL, yl, gl, 2)['scores']
    t_src = float(np.quantile(cal, Q))
    s_a, arg_a = DC.gate_scores(Fa, mu)
    s_e, arg_e = DC.gate_scores(Fe, mu)
    ka, sa_rec = rec_median(s_a, ra)
    ke, se_rec = rec_median(s_e, re_)
    s_a_rec_b, s_e_rec_b = broadcast(ka, sa_rec, ra), broadcast(ke, se_rec, re_)
    rows, extra = [], {}

    def finish(name, rej_ad, rej_ev, thr=None, level='window', note='', rec_eval=False):
        """known windows -> arg-max centre; rejected -> k-means (k = 3) fitted on rejected T_adapt windows."""
        raw = arg_e.copy()
        if rec_eval:
            raw = majority(arg_e, re_)
        if rej_ev.any():
            lab_k, C = kmeans_rej(Fa[rej_ad], Fe[rej_ev])
            if lab_k is None:
                lab_k = np.zeros(rej_ev.sum(), int)
            lk = np.zeros(len(Fe), int); lk[rej_ev] = lab_k
            if rec_eval:
                lk = majority(lk, re_)
            raw = np.where(rej_ev, 2 + lk, raw)
        m = metrics(ye, raw, ra, ya, rej_ad)
        m.update(rule=name, level=level, eval_uses_rec_ids=rec_eval, thr=thr, note=note)
        rows.append(m)

    # 1. native
    nat_ad = None if D['native_ad'] is None else (np.asarray(D['native_ad']) >= 2)
    m = metrics(ye, np.asarray(D['native_ev']), ra, ya, nat_ad); m.update(rule='R1_native', level='window', eval_uses_rec_ids=False, thr=None, note='')
    rows.append(m)
    # 2. source LOIO quantile, window level
    finish('R2_srcq05_win', s_a < t_src, s_e < t_src, t_src)
    # 3. record level on T_adapt with source threshold; threshold refit in the gap between accepted / rejected record medians
    acc_rec = sa_rec >= t_src
    if acc_rec.all() or (~acc_rec).all():
        t_r = t_src; note = 'all T_adapt records on one side: t = t_src'
    else:
        t_r = 0.5 * (sa_rec[acc_rec].min() + sa_rec[~acc_rec].max()); note = ''
    rej_ad_rec = s_a_rec_b < t_src
    finish('R3_srcq05_recAdapt_evalWin', rej_ad_rec, s_e < t_r, t_r, 'adapt-record', note)
    finish('R3_srcq05_recAdapt_evalRec', rej_ad_rec, s_e_rec_b < t_r, t_r, 'adapt-record', note, rec_eval=True)
    # 4. target-adaptive thresholds
    deg_w, gw = degenerate(s_a)
    deg_r, gr = degenerate(sa_rec)
    extra['degeneracy'] = dict(window=dict(deg=deg_w, **gw), record=dict(deg=deg_r, **gr))
    cands = {}
    cands['otsu'] = (otsu(s_a), otsu(sa_rec))
    cands['gmm'] = (gmm2(s_a)['thr'], gmm2(sa_rec)['thr'])
    gpw, gpr = gmm2(s_a, prior=cal), gmm2(sa_rec, prior=cal)
    extra['gmm_prior'] = dict(window=gpw, record=gpr)
    cands['gmmPrior'] = (gpw['thr'], gpr['thr'])
    for nm, (tw, tr) in cands.items():
        finish(f'R4_{nm}_win', s_a < tw, s_e < tw, tw, 'window')
        finish(f'R4_{nm}_rec_evalWin', s_a_rec_b < tr, s_e < tr, tr, 'adapt-record')
        finish(f'R4_{nm}_rec_evalRec', s_a_rec_b < tr, s_e_rec_b < tr, tr, 'adapt-record', rec_eval=True)
    # prior GMM + degeneracy fallback. Degenerate = the no-prior check flags, or the prior fit collapses (a weight < 0.05).
    # Fallback = the no-prior GMM threshold if only the prior fit collapsed, else the source quantile threshold.
    def pick(deg, gp, t_noprior):
        if deg:
            return t_src, 'fallback_src'
        if min(gp['w']) < 0.05:
            return t_noprior, 'fallback_noprior'
        return gp['thr'], ''
    tw, nw = pick(deg_w, gpw, cands['gmm'][0]); tr, nr = pick(deg_r, gpr, cands['gmm'][1])
    extra['deg_fallback'] = dict(window=nw, record=nr)
    finish('R4_gmmPrior+deg_win', s_a < tw, s_e < tw, tw, 'window', nw)
    finish('R4_gmmPrior+deg_rec_evalWin', s_a_rec_b < tr, s_e < tr, tr, 'adapt-record', nr)
    finish('R4_gmmPrior+deg_rec_evalRec', s_a_rec_b < tr, s_e_rec_b < tr, tr, 'adapt-record', nr, rec_eval=True)
    # ORACLE ceilings of a single max-cos threshold (NOT deployable): threshold chosen with T_adapt labels, or T_eval labels
    grid = np.unique(np.concatenate([s_a, s_e]))
    def h_at(t, s, y):
        raw = np.where(s < t, 2, arg_e if s is s_e else arg_a)
        return KR.openset_metrics(y, raw, KNOWN)['H']
    t_oa = max(grid[::3], key=lambda t: h_at(t, s_a, ya))
    finish('R0_ORACLE_thr_from_Tadapt_labels', s_a < t_oa, s_e < t_oa, float(t_oa), 'window', 'oracle')
    t_oe = max(grid[::3], key=lambda t: h_at(t, s_e, ye))
    finish('R0_ORACLE_thr_from_Teval_labels', s_a < t_oe, s_e < t_oe, float(t_oe), 'window', 'oracle')
    # 5. semi-supervised k-means (k = 2 known + 3 unknown)
    C, a = ss_kmeans_units(Fa, np.ones(len(Fa)), FL, yl)
    pe = ((Fe[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    m = metrics(ye, pe, ra, ya, a >= 2); m.update(rule='R5_sskm_win', level='window', eval_uses_rec_ids=False, thr=None, note=''); rows.append(m)
    keys = np.unique(ra)
    Um = np.stack([Fa[ra == k].mean(0) for k in keys]); wU = np.array([(ra == k).sum() for k in keys], float)
    C, a = ss_kmeans_units(Um, wU, FL, yl)
    a_win = broadcast(keys, a, ra)
    pe = ((Fe[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    m = metrics(ye, pe, ra, ya, a_win >= 2); m.update(rule='R5_sskm_mustlink_evalWin', level='adapt-record', eval_uses_rec_ids=False, thr=None, note=''); rows.append(m)
    ke2 = np.unique(re_)
    Ue = np.stack([Fe[re_ == k].mean(0) for k in ke2])
    pe_r = broadcast(ke2, ((Ue[:, None] - C[None]) ** 2).sum(-1).argmin(1), re_)
    m = metrics(ye, pe_r, ra, ya, a_win >= 2); m.update(rule='R5_sskm_mustlink_evalRec', level='adapt-record', eval_uses_rec_ids=True, thr=None, note=''); rows.append(m)
    # diagnostics (labels used: EVALUATION ONLY)
    isk_a, isk_e = np.isin(ya, KNOWN), np.isin(ye, KNOWN)
    qs = [5, 25, 50, 75, 95]
    extra['diag'] = dict(t_src=t_src, cal_q=np.percentile(cal, qs).round(3).tolist(),
                         ad_known_q=np.percentile(s_a[isk_a], qs).round(3).tolist(), ad_unk_q=np.percentile(s_a[~isk_a], qs).round(3).tolist(),
                         ev_known_q=np.percentile(s_e[isk_e], qs).round(3).tolist(), ev_unk_q=np.percentile(s_e[~isk_e], qs).round(3).tolist(),
                         auroc_ad_win=float(roc_auc_score(isk_a, s_a)), auroc_ev_win=float(roc_auc_score(isk_e, s_e)),
                         auroc_ad_rec=float(roc_auc_score(np.array([np.isin(ya[ra == k][0], KNOWN) for k in ka]), sa_rec)),
                         ad_rec_median=dict(zip([str(k) for k in ka], sa_rec.round(3).tolist())),
                         ad_true_known_share=float(isk_a.mean()),
                         argmax_known_acc_ev=float((np.array(KNOWN)[arg_e[isk_e]] == ye[isk_e]).mean()))
    for r in rows:
        r['split'] = s
    return rows, extra


if __name__ == '__main__':
    kind = sys.argv[1]
    allrows, extras = [], {}
    for s in SPLITS:
        try:
            r, e = run_split(kind, s)
        except FileNotFoundError as ex:
            print('skip', s, ex); continue
        allrows += r; extras[s] = e
    os.makedirs(f'{here}/../results', exist_ok=True)
    import csv
    cols = ['split', 'rule', 'level', 'eval_uses_rec_ids', 'KNO', 'UNK', 'H', 'known_false_unk', 'unk_cluster_acc', 'NMI', 'accept',
            'true_known_share', 'ad_accept', 'misrouted_ad_recs', 'n_ad_recs', 'thr', 'note', 'misrouted_list']
    with open(f'{here}/../results/rules_{kind}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for r in allrows:
            w.writerow({k: r.get(k) for k in cols})
    json.dump(extras, open(f'{here}/../results/rules_{kind}_extra.json', 'w'), indent=1, default=float)
    # split-level means per rule
    rules = list(dict.fromkeys(r['rule'] for r in allrows))
    print(f'{"rule":34s} n  KNO   UNK   H     ucAcc NMI   acc-true  misrec')
    for rn in rules:
        R = [r for r in allrows if r['rule'] == rn]
        mean = lambda k: np.nanmean([r[k] for r in R])
        print(f'{rn:34s} {len(R)} {mean("KNO"):.3f} {mean("UNK"):.3f} {mean("H"):.3f} {mean("unk_cluster_acc"):.3f} {mean("NMI"):.3f} '
              f'{mean("accept") - mean("true_known_share"):+.3f}  {np.nansum([r["misrouted_ad_recs"] for r in R]):.0f}/{sum(r["n_ad_recs"] for r in R)}  '
              f'H/split={[round(r["H"], 2) for r in R]}')
