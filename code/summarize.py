# EXPLORATORY (rescreen). Summaries of results/runs_*.csv and decisions_*.csv -> results/summary.txt (+ stdout)
import os, glob
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
R = f'{here}/../results'
runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/runs_C*.csv'))], ignore_index=True)
decs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/decisions_C*.csv'))], ignore_index=True)
nulls = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/null_C*.csv'))], ignore_index=True)
runs['negctrl'] = runs['negctrl'].fillna(False).astype(bool)
SPL = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))
M = ['KNO', 'UNK', 'H', 'ucAcc', 'NMI', 'rec_imp', 'rec_u3', 'rec_u4', 'misrec']
ORDER = ['E0p_native', 'E0p_otsu', 'HC_otsu', 'FUS_otsu', 'R_FUS', 'R_FUS_knn', 'R_FUS_small', 'R_FUS_pooledNull',
         'R_FUS_oracleWhich', 'R_FUS_alwaysSplit0', 'R_E0p', 'R_HC']
main = runs[~runs.negctrl]

P('== split mean (over 6 splits) per seed, and mean over 18 runs; spread = range of the per-seed split means ==')
P(f'{"variant":20s} ' + ' '.join(f'{m:>7s}' for m in M) + '   H/seed            misrec total/255')
for v in ORDER:
    d = main[main.variant == v]
    if d.empty: continue
    hs = d.groupby('seed')['H'].mean()
    P(f'{v:20s} ' + ' '.join(f'{d[m].mean():7.3f}' for m in M[:-1]) + f' {d.groupby("seed")["misrec"].sum().mean():7.1f}'
      + '   ' + ','.join(f'{x:.3f}' for x in hs) + f' (range {hs.max() - hs.min():.3f})')

P('\n== per split H: seed mean [min, max] ==')
P(f'{"variant":20s} ' + ' '.join(f'{s:>18s}' for s in SPL))
for v in ORDER:
    d = main[main.variant == v]
    if d.empty: continue
    cells = []
    for s in SPL:
        x = d[d.split == s]['H']
        cells.append(f'{x.mean():.3f} [{x.min():.2f},{x.max():.2f}]')
    P(f'{v:20s} ' + ' '.join(f'{c:>18s}' for c in cells))

P('\n== per split, seed mean: KNO / UNK / impeller recall / ucAcc / misrec ==')
for v in ['E0p_native', 'E0p_otsu', 'HC_otsu', 'FUS_otsu', 'R_FUS']:
    d = main[main.variant == v].groupby('split')[['KNO', 'UNK', 'rec_imp', 'ucAcc', 'NMI', 'misrec']].mean()
    P(v); P(d.round(3).to_string())


def paired(a, b, metric='H', B=10000):
    da = main[main.variant == a].set_index(['split', 'seed'])[metric]
    db = main[main.variant == b].set_index(['split', 'seed'])[metric]
    diff = (da - db).dropna()
    per_split = diff.groupby(level=0).mean()
    rng = np.random.default_rng(0)
    bs = [per_split.values[rng.integers(0, len(per_split), len(per_split))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return diff.mean(), lo, hi, int((diff > 0).sum()), int((diff < 0).sum()), len(diff), per_split


P('\n== paired differences over 18 runs (mean; bootstrap 95 % CI over the 6 splits of per-split seed means; runs higher / lower) ==')
for a in ['R_FUS', 'FUS_otsu', 'HC_otsu', 'R_FUS_knn', 'R_FUS_small', 'R_FUS_pooledNull', 'R_FUS_oracleWhich', 'R_FUS_alwaysSplit0', 'R_E0p', 'R_HC', 'E0p_otsu']:
    for b in ['E0p_native', 'E0p_otsu', 'FUS_otsu']:
        if a == b: continue
        for metric in ['H'] + (['rec_imp', 'KNO'] if a == 'R_FUS' else []):
            m, lo, hi, nh, nl, n, ps = paired(a, b, metric)
            P(f'{a:20s} - {b:11s} {metric:7s} mean {m:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  higher {nh}/{n} lower {nl}/{n}  per-split ' + ','.join(f'{x:+.2f}' for x in ps.reindex(SPL)))

P('\n== seed noise reference: |H(seed i) - H(seed j)| for E0p_native and E0p_otsu, mean over splits and pairs ==')
for v in ['E0p_native', 'E0p_otsu', 'FUS_otsu', 'R_FUS']:
    d = main[main.variant == v].pivot(index='split', columns='seed', values='H')
    pd_ = [abs(d[i] - d[j]).mean() for i in d.columns for j in d.columns if i < j]
    P(f'{v:12s} mean |dH| between seeds {np.mean(pd_):.3f}; per-split seed range mean {(d.max(axis=1) - d.min(axis=1)).mean():.3f}; split-mean range {d.mean(axis=0).max() - d.mean(axis=0).min():.3f}')

P('\n== SPLIT / WHICH decisions (T_adapt labels used ONLY for this diagnostic) ==')
decs['negctrl'] = decs['negctrl'].astype(bool)
for neg in (False, True):
    P(f'-- negctrl={neg} (impeller removed from T_adapt and T_eval)' if neg else '-- main')
    for v in ['R_FUS', 'R_FUS_pooledNull', 'R_E0p', 'R_HC', 'R_FUS_knn']:
        d = decs[(decs.variant == v) & (decs.negctrl == neg)]
        if d.empty: continue
        for c in (0, 1):
            e = d[d.cls == c]
            sp = e.split_made.astype(bool); sh = e.should.astype(bool)
            wok = e[sp & sh].which_ok
            P(f'{v:18s} class{c}: n={len(e)} should={sh.sum()} split={sp.sum()} correct={(sp == sh).sum()} '
              f'TP={(sp & sh).sum()} FP(false split)={(sp & ~sh).sum()} FN={(~sp & sh).sum()} '
              f'WHICH ok={int((wok == True).sum())}/{len(wok)}  false split with 0 unknown windows inside={(sp & (e.n_unk_in == 0)).sum()}/{(e.n_unk_in == 0).sum()}')
P('\nper split x seed (R_FUS, main): class, n_acc, n_unk_in, n_imp_in, should, split, which_ok, sil, purity, thr_sil, thr_pur, rec_c0/rec_c1, win_c0/win_c1, cos_center')
d = decs[(decs.variant == 'R_FUS') & (~decs.negctrl)]
for _, r in d.iterrows():
    P(f"{r.split} s{r.seed} c{r.cls} n={r.n_acc:3d} unk={r.n_unk_in:3d} imp={r.n_imp_in:3d} should={r.should!s:5s} split={r.split_made!s:5s} which={r.which_ok!s:5s} "
      f"sil={r.sil:.3f} pur={r.purity:.2f} thr=({r.thr_sil:.3f},{r.thr_pur:.2f}) rec={r.rec_c0}/{r.rec_c1} win={r.win_c0}/{r.win_c1} cos={r.cos_center} knn={r.knn_sim}")
P('\nper split x seed (R_FUS, negctrl):')
d = decs[(decs.variant == 'R_FUS') & (decs.negctrl)]
for _, r in d.iterrows():
    P(f"{r.split} s{r.seed} c{r.cls} n={r.n_acc:3d} unk={r.n_unk_in:3d} split={r.split_made!s:5s} sil={r.sil:.3f} pur={r.purity:.2f} thr=({r.thr_sil:.3f},{r.thr_pur:.2f}) rec={r.rec_c0}/{r.rec_c1} win={r.win_c0}/{r.win_c1}")

P('\n== composition of the MOVED sub-cluster for every split made (diagnostic). harmful = moved cluster majority known ==')
for neg in (False, True):
    for v in ['R_FUS', 'R_FUS_knn', 'R_E0p', 'R_HC']:
        d = decs[(decs.variant == v) & (decs.negctrl == neg) & decs.split_made.astype(bool)]
        for c in (0, 1):
            e = d[d.cls == c]
            if e.empty: continue
            harm = e.moved_known > e.moved_unk
            P(f'neg={neg!s:5s} {v:10s} class{c}: splits {len(e)}  harmful {int(harm.sum())}  useful {int((~harm).sum())}  '
              f'moved unknown {int(e.moved_unk.sum())} (impeller {int(e.moved_imp.sum())}) moved known {int(e.moved_known.sum())}')
P('negctrl R_FUS splits: ' + '; '.join(f"{r.split} s{r.seed} c{r.cls} moved unk/known {r.moved_unk}/{r.moved_known}" for _, r in decs[(decs.variant == 'R_FUS') & decs.negctrl & decs.split_made.astype(bool)].iterrows()))
P('main R_FUS class-1 splits: ' + '; '.join(f"{r.split} s{r.seed} moved unk/known {r.moved_unk}/{r.moved_known}" for _, r in decs[(decs.variant == 'R_FUS') & ~decs.negctrl & decs.split_made.astype(bool) & (decs.cls == 1)].iterrows()))
P('main R_FUS class-0 splits: ' + '; '.join(f"{r.split} s{r.seed} moved imp/unk/known {r.moved_imp}/{r.moved_unk}/{r.moved_known}" for _, r in decs[(decs.variant == 'R_FUS') & ~decs.negctrl & decs.split_made.astype(bool) & (decs.cls == 0)].iterrows()))

P('\n== WHICH-rule sensitivity among R_FUS splits that should split (same clusters, alternative rules) ==')
d = decs[(decs.variant == 'R_FUS') & (~decs.negctrl) & decs.split_made.astype(bool) & decs.should.astype(bool)]
P(f'center ok {int(d.which_ok.astype(bool).sum())}/{len(d)}')
for v in ['R_FUS_knn', 'R_FUS_small', 'R_FUS_oracleWhich']:
    e = decs[(decs.variant == v) & (~decs.negctrl) & decs.split_made.astype(bool) & decs.should.astype(bool)]
    P(f'{v} ok {int((e.which_ok == True).sum())}/{len(e)}')

P('\n== negative control: H and misrouted records (impeller removed) ==')
neg = runs[runs.negctrl]
for v in ['FUS_otsu', 'R_FUS', 'R_FUS_pooledNull', 'R_E0p', 'R_HC']:
    d = neg[neg.variant == v]
    P(f'{v:18s} H {d.H.mean():.3f} KNO {d.KNO.mean():.3f} UNK {d.UNK.mean():.3f} misrec/seed {d.groupby("seed").misrec.sum().mean():.1f}'
      + (f'  split c0 {d.split_c0.astype(bool).sum()}/{len(d)} c1 {d.split_c1.astype(bool).sum()}/{len(d)}' if 'split_c0' in d and d.split_c0.notna().any() else ''))
m, lo, hi, nh, nl, n, ps = (lambda: None)() or (0, 0, 0, 0, 0, 0, None)
a = neg[neg.variant == 'R_FUS'].set_index(['split', 'seed']).H; b = neg[neg.variant == 'FUS_otsu'].set_index(['split', 'seed']).H
P(f'negctrl R_FUS - FUS_otsu H mean {(a - b).mean():+.3f} higher {(a - b > 0).sum()} lower {(a - b < 0).sum()} of {len(a)}')

P('\n== null calibration (source only) ==')
for (sp, nl_), g in nulls[~nulls.negctrl.astype(bool)].groupby(['space', 'null']):
    P(f'{sp:4s} {nl_:6s} units/split-seed ~{g.groupby(["split", "seed"]).unit.nunique().mean():.1f}  sil q50 {g.sil.median():.3f} q95 {g.sil.quantile(.95):.3f}  '
      f'purity q50 {g.purity.median():.2f} q95 {g.purity.quantile(.95):.2f}  size_ok {g.ok_size.mean():.2f}  fires {g.fires.mean():.3f}')
thr = decs[(decs.variant == 'R_FUS') & (~decs.negctrl)].groupby(['split', 'seed'])[['thr_sil', 'thr_pur']].first()
P('R_FUS thresholds per split/seed:\n' + thr.round(3).to_string())

P('\n== misrouted T_adapt recordings, R_FUS seed 0 / 1 / 2 ==')
for _, r in main[main.variant.isin(['E0p_otsu', 'FUS_otsu', 'R_FUS'])].sort_values(['variant', 'split', 'seed']).iterrows():
    P(f'{r.variant:9s} {r.split} s{r.seed} {int(r.misrec)} {r.misrec_list}')

txt = '\n'.join(out)
open(f'{R}/summary.txt', 'w').write(txt)
print(txt)
