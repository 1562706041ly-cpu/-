# EXPLORATORY (rescreen). Pipeline R: Otsu gate on max-cos to known source centres + label-free re-screening inside each
# accepted known class (2-means; SPLIT test calibrated on SOURCE windows only; WHICH rule fixed a priori) + k-means(3)
# on rejected + moved T_adapt windows; T_eval is only scored (no T_eval-based fitting).
# Fitting uses: labelled source windows (centres), labelled + unlabelled SOURCE windows of the known classes with their
# labels and installations (null calibration of the SPLIT test, as specified by the task), T_adapt windows and T_adapt
# recording ids. T_adapt labels: diagnostics only. T_eval: evaluation only.
# usage: python rescreen.py            -> ../results/runs.csv, decisions.csv, null.csv
import os, sys, json, csv
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import da_common as DC
import kr_modules as KR
from offline_rules import otsu

KNOWN = [0, 1]
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2').split(',')]
l2n = DC.l2n
# ---- fixed in advance (before any run of this script) ----
MIN_WIN = 10        # each sub-cluster needs >= 10 windows
MIN_REC = 2         # ... and >= 2 recordings (recording -> cluster by majority; recordings with >= 3 windows in the set)
REC_MIN_WIN = 3     # a recording counts for purity / recording counts only with >= 3 windows in the set
PURE = 0.9          # a recording is 'pure' if >= 90 % of its windows fall in one sub-cluster
NULL_Q = 0.95       # thresholds = 95 % quantile of the source null statistics
NULL_B = 50         # subsamples per null unit
NULL_FRAC = 0.8     # subsample fraction
KNN = 20            # neighbours for the kNN WHICH variant


def load_e0p(s, seed):
    c, f = s.split('_f')
    if seed == 0:   # reused from diag-explore (same code path, same torch 2.15.0+cpu)
        z = np.load(f'{here}/../../diag-explore/feats/E0p_{s}.npz', allow_pickle=True)
        fg = np.load(f'{here}/../../diag-explore/code/runs_paderborn/X_E0p_{c}_f{f}_seed0/feat_gcd_PADERBORN_seed0.npz')
    else:
        z = np.load(f'{here}/../feats/E0p_{s}_s{seed}.npz', allow_pickle=True)
        fg = np.load(f'{here}/runs_paderborn/X_E0p_{c}_f{f}_seed{seed}/feat_gcd_PADERBORN_seed{seed}.npz')
    n_ad = len(z['y_ad'])
    assert (fg['yu'][-n_ad:] == z['y_ad']).all() and (z['yv_native'] == z['y_ev']).all()
    return dict(F_src=z['F_src'], y_src=z['y_src'], lab=z['lab_src'], inst=z['inst_src'].astype(str), rec_src=z['rec_src'].astype(str),
                F_ad=z['F_ad'], y_ad=z['y_ad'], rec_ad=z['rec_ad'].astype(str), F_ev=z['F_ev'], y_ev=z['y_ev'], rec_ev=z['rec_ev'].astype(str),
                native_ev=np.asarray(z['raw_V_native']), native_ad=np.asarray(fg['pu'][-n_ad:]), H_native=float(z['H_native']))


def load_hc(s):
    return np.load(f'{here}/../feats/HC_{s}.npz', allow_pickle=True)


def build_space(D, H, kind, ad_mask=None, ev_mask=None):
    """Standardise each block on source + T_adapt, weight blocks equally (1/sqrt(dim)), concatenate, L2-normalise."""
    am = np.ones(len(D['y_ad']), bool) if ad_mask is None else ad_mask
    em = np.ones(len(D['y_ev']), bool) if ev_mask is None else ev_mask
    blocks = []
    if kind in ('E0p', 'FUS'):
        blocks.append((D['F_src'], D['F_ad'][am], D['F_ev'][em]))
    if kind in ('HC', 'FUS'):
        blocks.append((H['H_src'], H['H_ad'][am], H['H_ev'][em]))
    S, A, E = [], [], []
    for bs, ba, be in blocks:
        ref = np.concatenate([bs, ba]).astype(np.float64)
        mu, sd = ref.mean(0), ref.std(0) + 1e-8
        w = 1.0 / np.sqrt(bs.shape[1])
        S.append((bs - mu) / sd * w); A.append((ba - mu) / sd * w); E.append((be - mu) / sd * w)
    return l2n(np.hstack(S)), l2n(np.hstack(A)), l2n(np.hstack(E))


# ------------------------------------------------------------------ split test
def two_means(X, seed=0):
    km = KMeans(2, n_init=10, random_state=seed).fit(X)
    return km.labels_, km.cluster_centers_


def split_stats(X, rec):
    """Label-free statistics of a 2-means split of X. Returns dict and (labels, centres)."""
    out = dict(n=len(X))
    if len(X) < 2 * MIN_WIN:
        out.update(sil=np.nan, purity=np.nan, n_rec=0, rec_c0=0, rec_c1=0, win_c0=len(X), win_c1=0, ok_size=False)
        return out, None
    lab, C = two_means(X)
    out['sil'] = float(silhouette_score(X, lab)) if len(np.unique(lab)) == 2 else np.nan
    keys = [r for r in np.unique(rec) if (rec == r).sum() >= REC_MIN_WIN]
    fr = np.array([lab[rec == r].mean() for r in keys])
    out['n_rec'] = len(keys)
    out['purity'] = float(np.mean((fr >= PURE) | (fr <= 1 - PURE))) if keys else np.nan
    maj = fr > 0.5
    out['rec_c0'], out['rec_c1'] = int((~maj).sum()), int(maj.sum())
    out['win_c0'], out['win_c1'] = int((lab == 0).sum()), int((lab == 1).sum())
    out['ok_size'] = bool(min(out['win_c0'], out['win_c1']) >= MIN_WIN and min(out['rec_c0'], out['rec_c1']) >= MIN_REC)
    return out, (lab, C)


def null_calibration(Fs, ys, inst, rec_src, pooled=False, seed=0):
    """Source-only null: split test on known-class source windows (labelled + unlabelled). Unit = one source installation of
    a known class (primary; mirrors the target, which holds one installation per class) or all source installations of
    the class pooled (sensitivity). NULL_B random subsamples (NULL_FRAC of the unit) per unit."""
    rng = np.random.default_rng(1000 + seed)
    rows = []
    for c in KNOWN:
        units = [np.unique(inst[ys == c])] if pooled else [[g] for g in np.unique(inst[ys == c])]
        for u in units:
            idx = np.where((ys == c) & np.isin(inst, u))[0]
            for b in range(NULL_B):
                sub = rng.choice(idx, int(round(NULL_FRAC * len(idx))), replace=False)
                st, _ = split_stats(Fs[sub], rec_src[sub])
                st.update(cls=c, unit='+'.join(u), b=b)
                rows.append(st)
    sil = np.array([r['sil'] for r in rows]); pur = np.array([r['purity'] for r in rows])
    thr = dict(sil=float(np.nanquantile(sil, NULL_Q)), purity=float(np.nanquantile(pur, NULL_Q)))
    for r in rows:
        r['fires'] = bool(r['ok_size'] and r['sil'] >= thr['sil'] and r['purity'] >= thr['purity'])
    thr['null_fire_rate'] = float(np.mean([r['fires'] for r in rows]))
    thr['null_size_ok_rate'] = float(np.mean([r['ok_size'] for r in rows]))
    return thr, rows


# ------------------------------------------------------------------ pipeline
def pipeline(Fs, ys, lab, Fa, Fe, ra, thr_null=None, which='center', oracle_ya=None, force=None):
    """thr_null None -> no re-screening. which: 'center' (primary), 'knn', 'small', 'oracle' (uses T_adapt labels; diagnostic).
    force: optional {class: bool} overriding the SPLIT decision (diagnostic only)."""
    FL, yl = Fs[lab], ys[lab]
    mu = DC.class_centers(FL, yl, 2)
    s_a, arg_a = DC.gate_scores(Fa, mu)
    s_e, arg_e = DC.gate_scores(Fe, mu)
    t = otsu(s_a)
    rej_a, rej_e = s_a < t, s_e < t
    moved_a = np.zeros(len(Fa), bool); moved_e = np.zeros(len(Fe), bool)
    info = {}
    for c in KNOWN:
        A = (~rej_a) & (arg_a == c)
        d = dict(n_acc=int(A.sum()), split=False)
        if thr_null is not None:
            st, model = split_stats(Fa[A], ra[A])
            d.update(st)
            fire = bool(model is not None and st['ok_size'] and st['sil'] >= thr_null['sil'] and st['purity'] >= thr_null['purity'])
            if force is not None and model is not None:
                fire = bool(force[c])
            d['split'] = fire
            if model is not None:
                labs, C = model
                Cn = l2n(C)
                cos_c = Cn @ mu[c]
                d['cos_center'] = cos_c.round(4).tolist()
                FLc = FL[yl == c]
                knn = [np.sort(Fa[A][labs == j] @ FLc.T, 1)[:, -KNN:].mean() for j in (0, 1)]
                d['knn_sim'] = np.round(knn, 4).tolist()
                if which == 'center':
                    nov = int(np.argmin(cos_c))
                elif which == 'knn':
                    nov = int(np.argmin(knn))
                elif which == 'small':
                    nov = int(np.argmin([(labs == 0).sum(), (labs == 1).sum()]))
                elif which == 'oracle':
                    ya = oracle_ya[A]
                    nov = int(np.argmax([np.mean(~np.isin(ya[labs == j], KNOWN)) for j in (0, 1)]))
                d['novel'] = nov
                d['_labs'] = labs
                if fire:
                    ia = np.where(A)[0]
                    moved_a[ia[labs == nov]] = True
                    Be = (~rej_e) & (arg_e == c)
                    ie = np.where(Be)[0]
                    if len(ie):
                        de = ((Fe[ie][:, None] - C[None]) ** 2).sum(-1).argmin(1)
                        moved_e[ie[de == nov]] = True
        d['_A'] = A
        info[c] = d
    unk_a, unk_e = rej_a | moved_a, rej_e | moved_e
    raw = arg_e.copy()
    if unk_e.any():
        lk, kinfo = DC.kmeans_unknown(Fa[unk_a], Fe[unk_e], k=3, seed=0)
        raw[unk_e] = 2 + lk
    return raw, unk_a, info, dict(t=t)


def evaluate(ye, raw, ra, ya, unk_a):
    op = KR.openset_metrics(ye, raw, KNOWN)
    m2 = DC.cluster_acc(ye, raw, KNOWN, True)[0]
    out = dict(KNO=op['known_acc'], UNK=op['unk_recall'], H=op['H'], ucAcc=m2['new'], NMI=m2['nmi'],
               rec_imp=op.get('unk_recall_class2', np.nan), rec_u3=op.get('unk_recall_class3', np.nan), rec_u4=op.get('unk_recall_class4', np.nan))
    if unk_a is not None:
        bad, lst = 0, []
        for r in np.unique(ra):
            m = ra == r
            dec = unk_a[m].mean() > 0.5
            if dec != (not np.isin(ya[m][0], KNOWN)):
                bad += 1; lst.append(f'{r}->{"U" if dec else "K"}')
        out['misrec'] = bad; out['misrec_list'] = ';'.join(lst)
    else:
        out['misrec'] = np.nan; out['misrec_list'] = ''
    return out


def truth_for_class(A, labs, nov, ya, ra):
    """Diagnostic (T_adapt labels): should class c be split? = some unknown-class T_adapt recording has >= 50 % of its
    windows inside the accepted set A. WHICH correct = chosen novel cluster has the higher unknown-window fraction."""
    should = False
    for r in np.unique(ra[~np.isin(ya, KNOWN)]):
        m = ra == r
        if A[m].mean() >= 0.5:
            should = True
    n_unk = int((A & ~np.isin(ya, KNOWN)).sum())
    n_imp = int((A & (ya == 2)).sum())
    wc = None
    if labs is not None:
        yA = ya[A]
        fu = [np.mean(~np.isin(yA[labs == j], KNOWN)) if (labs == j).any() else 0 for j in (0, 1)]
        wc = bool(fu[nov] > fu[1 - nov]) if should else None
    return should, n_unk, n_imp, wc


VARIANTS = [  # name, space, rescreen null ('inst' / 'pooled' / None), which
    ('E0p_otsu', 'E0p', None, None),
    ('HC_otsu', 'HC', None, None),
    ('FUS_otsu', 'FUS', None, None),
    ('R_FUS', 'FUS', 'inst', 'center'),          # primary
    ('R_FUS_knn', 'FUS', 'inst', 'knn'),
    ('R_FUS_small', 'FUS', 'inst', 'small'),
    ('R_FUS_pooledNull', 'FUS', 'pooled', 'center'),
    ('R_FUS_oracleWhich', 'FUS', 'inst', 'oracle'),
    ('R_FUS_alwaysSplit0', 'FUS', 'always0', 'center'),
    ('R_E0p', 'E0p', 'inst', 'center'),
    ('R_HC', 'HC', 'inst', 'center'),
]


def run_one(s, seed, negctrl=False):
    D = load_e0p(s, seed); H = load_hc(s)
    assert (H['y_ad'] == D['y_ad']).all() and (H['y_ev'] == D['y_ev']).all() and (H['y_src'] == D['y_src']).all()
    am = np.ones(len(D['y_ad']), bool); em = np.ones(len(D['y_ev']), bool)
    if negctrl:
        am, em = D['y_ad'] != 2, D['y_ev'] != 2
    ya, ye, ra = D['y_ad'][am], D['y_ev'][em], D['rec_ad'][am]
    ys, lab, inst, rsrc = D['y_src'], D['lab'].astype(bool), D['inst'], D['rec_src']
    rows, decs, nulls = [], [], []
    if not negctrl:
        m = evaluate(ye, D['native_ev'], ra, ya, D['native_ad'] >= 2)
        m.update(split=s, seed=seed, variant='E0p_native'); rows.append(m)
    spaces, thr_cache = {}, {}
    for name, sp, nul, which in VARIANTS:
        if negctrl and name not in ('FUS_otsu', 'R_FUS', 'R_FUS_pooledNull', 'R_E0p', 'R_HC'):
            continue
        if sp not in spaces:
            spaces[sp] = build_space(D, H, sp, am, em)
        Fs, Fa, Fe = spaces[sp]
        thr = None
        if nul in ('inst', 'pooled'):
            key = (sp, nul)
            if key not in thr_cache:
                thr_cache[key], nr = null_calibration(Fs, ys, inst, rsrc, pooled=(nul == 'pooled'), seed=seed)
                for r in nr:
                    r.update(split=s, seed=seed, space=sp, null=nul, negctrl=negctrl)
                nulls += nr
            thr = thr_cache[key]
        elif nul == 'always0':   # diagnostic: always split class 0 (healthy), never class 1
            thr = dict(sil=np.nan, purity=np.nan)
        force = {0: True, 1: False} if nul == 'always0' else None
        raw, unk_a, info, g = pipeline(Fs, ys, lab, Fa, Fe, ra, thr, which or 'center', ya, force)
        m = evaluate(ye, raw, ra, ya, unk_a)
        m.update(split=s, seed=seed, variant=name, otsu_t=g['t'], negctrl=negctrl)
        if thr is not None:
            m.update(thr_sil=thr['sil'], thr_pur=thr['purity'], null_fire=thr.get('null_fire_rate', np.nan))
            for c in KNOWN:
                d = info[c]
                should, n_unk, n_imp, wc = truth_for_class(d['_A'], d.get('_labs'), d.get('novel', 0), ya, ra)
                mv_unk = mv_kn = mv_imp = 0
                if d['split']:   # composition of the moved (novel) sub-cluster -- diagnostic only
                    yA = ya[d['_A']][d['_labs'] == d['novel']]
                    mv_unk, mv_kn, mv_imp = int((~np.isin(yA, KNOWN)).sum()), int(np.isin(yA, KNOWN).sum()), int((yA == 2).sum())
                decs.append(dict(split=s, seed=seed, variant=name, negctrl=negctrl, cls=c, n_acc=d['n_acc'], n_unk_in=n_unk, n_imp_in=n_imp,
                                 should=should, split_made=d['split'], correct=(d['split'] == should), which_ok=(wc if d['split'] else None),
                                 sil=d.get('sil'), purity=d.get('purity'), n_rec=d.get('n_rec'), rec_c0=d.get('rec_c0'), rec_c1=d.get('rec_c1'),
                                 win_c0=d.get('win_c0'), win_c1=d.get('win_c1'), ok_size=d.get('ok_size'), cos_center=d.get('cos_center'),
                                 knn_sim=d.get('knn_sim'), novel=d.get('novel'), thr_sil=thr['sil'], thr_pur=thr['purity'],
                                 moved_unk=mv_unk, moved_known=mv_kn, moved_imp=mv_imp))
                m[f'split_c{c}'] = d['split']
        rows.append(m)
    return rows, decs, nulls


if __name__ == '__main__':
    import time
    allr, alld, alln = [], [], []
    only = os.environ.get('ONLY')
    for s in SPLITS:
        if only and s != only:
            continue
        for seed in SEEDS:
            for neg in (False, True):
                t0 = time.time()
                r, d, n = run_one(s, seed, neg)
                allr += r; alld += d; alln += n
                print(f'{s} seed{seed} neg={neg} {time.time() - t0:.1f}s', flush=True)
    os.makedirs(f'{here}/../results', exist_ok=True)
    suf = os.environ.get('SUFFIX', '')

    def dump(rows, fn):
        cols = list(dict.fromkeys(k for r in rows for k in r if not k.startswith('_')))
        with open(f'{here}/../results/{fn}{suf}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, cols); w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in cols})
    dump(allr, 'runs'); dump(alld, 'decisions'); dump(alln, 'null')
