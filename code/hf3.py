"""Offline open-set rule (same as E0'+Otsu in diag-explore) on handcrafted features, E0' features and their fusion.
No network training. Uses the frozen E0' seed-0 CPU features from .work/diag-explore/feats (read only).
Feature sets are fixed a priori (not selected with unknown labels)."""
import numpy as np, os, json, csv
from scipy import stats
ROOT = '/projects/sandbox'; OUT = os.path.join(ROOT, 'handfeat', 'out')
H5 = np.load(os.path.join(OUT, 'features.npz'), allow_pickle=False)
FALL, names, sdep = H5['F'], H5['names'], H5['scale_dep']
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
KNOWN = [0, 1]
is_time = np.array([any(k in n for k in ('_rms', '_p2p', '_kurt', '_skew', '_crest', '_impulse', '_shape', '_clearance')) and '_env' not in n
                    for n in names]) | np.array([n.startswith('rmsratio') for n in names])
is_phys = np.array([('_H' in n and 'x_' in n) or '_env' in n for n in names])
SETS = {'HC_all': np.ones(len(names), bool), 'HC_scaleinv': ~sdep, 'HC_time': is_time, 'HC_phys': is_phys}

def otsu(x, nbins=256):
    h, e = np.histogram(x, nbins); c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(e[1:][np.argmax(w0 * w1 * (m0 - m1) ** 2)])
def l2n(a): return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
def auc(pos, neg):
    rk = stats.rankdata(np.concatenate([pos, neg])); return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def kmeans(A, k=3, seed=0, n_init=10, iters=100):
    rng = np.random.default_rng(seed); best = None
    for _ in range(n_init):
        C = A[rng.choice(len(A), k, replace=False)]
        for _ in range(iters):
            a = ((A[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C2 = np.array([A[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
            if np.allclose(C2, C): break
            C = C2
        inert = ((A - C[a]) ** 2).sum()
        if best is None or inert < best[0]: best = (inert, C)
    return best[1]
def hmean(a, b): return 0 if a + b == 0 else 2 * a * b / (a + b)

def build(split, setname, pernorm=False):
    c, k = split.split('_'); fold = k[1]
    d = np.load(os.path.join(ROOT, f'data-v2-work/out_v2/motor2_100_ch1245_{c}_fold{fold}.npz'))
    e = np.load(os.path.join(ROOT, f'.work/diag-explore/feats/E0p_{split}.npz'))
    va = d['val_part'] == 0
    itr, iva, ive = d['train_pool_index'], d['val_pool_index'][va], d['val_pool_index'][~va]
    blocks = []
    def std_block(S, A, E, gS=None):
        if pernorm:   # per-domain standardisation: each source installation index and the target separately
            out = []
            Sx = S.copy()
            for g in np.unique(gS):
                m = gS == g; mu, sd = Sx[m].mean(0), Sx[m].std(0) + 1e-8; Sx[m] = (Sx[m] - mu) / sd
            T = np.vstack([A, E]); mu, sd = A.mean(0), A.std(0) + 1e-8
            return Sx, (A - mu) / sd, (E - mu) / sd
        Z = np.vstack([S, A]); mu, sd = Z.mean(0), Z.std(0) + 1e-8
        return (S - mu) / sd, (A - mu) / sd, (E - mu) / sd
    gS = np.array([int(s.split()[-1]) for s in d['train_installation']])
    parts = setname.split('+')
    for p in parts:
        if p == 'E0p':
            S, A, E = e['F_src'], e['F_ad'], e['F_ev']   # already standardised + used as in diag-explore
            S, A, E = std_block(S, A, E, gS) if pernorm else (S, A, E)
        else:
            m = SETS[p]; S, A, E = std_block(FALL[itr][:, m], FALL[iva][:, m], FALL[ive][:, m], gS)
        w = 1 / np.sqrt(S.shape[1]) if len(parts) > 1 else 1.0   # equal block weight in fusion
        blocks.append((S * w, A * w, E * w))
    S = np.hstack([b[0] for b in blocks]); A = np.hstack([b[1] for b in blocks]); E = np.hstack([b[2] for b in blocks])
    return dict(S=l2n(S), A=l2n(A), E=l2n(E), lab=e['lab_src'], ys=d['y_train'], ya=d['y_val'][va], ye=d['y_val'][~va],
                ra=d['val_recording'][va], cls=[str(x) for x in d['class_names']])

def run(split, setname, pernorm=False):
    D = build(split, setname, pernorm)
    FL, yl = D['S'][D['lab']], D['ys'][D['lab']]
    mu = l2n(np.vstack([FL[yl == c].mean(0) for c in KNOWN]))
    sa = D['A'] @ mu.T; se = D['E'] @ mu.T
    s_a, s_e = sa.max(1), se.max(1)
    t = otsu(s_a)
    rej_a = s_a < t; rej_e = s_e < t
    pred_e = np.where(rej_e, 2, se.argmax(1))
    ye, ya = D['ye'], D['ya']
    knw = np.isin(ye, KNOWN)
    KNO = float((pred_e[knw] == ye[knw]).mean()); UNK = float(rej_e[~knw].mean())
    imp = D['cls'].index('impeller')
    out = dict(split=split, set=setname, pernorm=pernorm, KNO=KNO, UNK=UNK, H=hmean(KNO, UNK),
               imp_recall=float(rej_e[ye == imp].mean()),
               auroc_ad=float(auc(-s_a[~np.isin(ya, KNOWN)], -s_a[np.isin(ya, KNOWN)])),
               auroc_imp_vs_healthy_ad=float(auc(-s_a[ya == imp], -s_a[ya == 0])),
               accept_minus_true=float((~rej_e).mean() - knw.mean()))
    for u in (3, 4):
        out[f'recall_{D["cls"][u]}'] = float(rej_e[ye == u].mean())
    # misrouted T_adapt recordings (majority of window decisions)
    bad = []
    for r in np.unique(D['ra']):
        m = D['ra'] == r
        if (rej_a[m].mean() > 0.5) != (not np.isin(ya[m][0], KNOWN)): bad.append(r)
    out['misrouted'] = len(bad); out['n_rec'] = len(np.unique(D['ra'])); out['mis_imp'] = sum('impeller' in b for b in bad)
    # unknown clustering on rejected windows (k-means k=3 fitted on rejected T_adapt), cluster accuracy on T_eval rejected unknowns
    if rej_a.sum() >= 3 and rej_e.sum() > 0:
        C = kmeans(D['A'][rej_a]); lab = ((D['E'][rej_e][:, None] - C[None]) ** 2).sum(-1).argmin(1)
        yy = ye[rej_e]; mu_ = ~np.isin(yy, KNOWN)
        if mu_.any():
            from itertools import permutations
            best = max(sum((lab[mu_] == p[j]) & (yy[mu_] == u) for j, u in enumerate((2, 3, 4))).sum() for p in permutations(range(3)))
            out['unk_clu_acc'] = float(best / (~knw).sum())
    return out

rows = []
SETNAMES = ['E0p', 'HC_all', 'HC_scaleinv', 'HC_time', 'HC_phys', 'E0p+HC_all', 'E0p+HC_time', 'E0p+HC_scaleinv']
for pn in (False, True):
    for sn in SETNAMES:
        for sp in SPLITS:
            rows.append(run(sp, sn, pn))
keys = ['KNO', 'UNK', 'H', 'imp_recall', 'recall_pump bearing', 'auroc_ad', 'auroc_imp_vs_healthy_ad', 'accept_minus_true', 'misrouted', 'mis_imp', 'unk_clu_acc']
with open(os.path.join(OUT, 'gate_rules.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=sorted(set().union(*[r.keys() for r in rows]))); w.writeheader(); [w.writerow(r) for r in rows]
lines = []
lines.append('set | pernorm | ' + ' | '.join(keys) + ' | per-split H')
for pn in (False, True):
    for sn in SETNAMES:
        R = [r for r in rows if r['set'] == sn and r['pernorm'] == pn]
        def mval(k):
            v = [r.get(k, np.nan) for r in R]
            return np.nansum(v) if k in ('misrouted', 'mis_imp') else np.nanmean(v)
        lines.append(f'{sn} | {int(pn)} | ' + ' | '.join(f'{mval(k):.3f}' if k not in ('misrouted', 'mis_imp') else f'{int(mval(k))}' for k in keys)
                     + ' | ' + ', '.join(f'{r["H"]:.2f}' for r in R))
open(os.path.join(OUT, 'gate_summary.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
# recall of 5th class name per split
print([ (r['split'], {k: round(v, 2) for k, v in r.items() if k.startswith('recall_')}) for r in rows if r['set'] == 'HC_all' and not r['pernorm']])
