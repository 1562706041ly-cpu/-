# EXPLORATORY (cluster-etf). Summary tables + paired differences (bootstrap over the 6 splits of per-split seed means).
import os, sys, glob
here = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import pandas as pd

d = pd.read_csv(f'{here}/runs.csv')
ref = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{here}/../rescreen/results/runs_*.csv'))])
ref = ref[ref.variant.isin(['E0p_native', 'R_FUS', 'FUS_otsu'])]
ref = ref[(ref.variant == 'E0p_native') | (ref.negctrl.astype(str) == 'False')]
ref = ref.rename(columns={'variant': 'method'})[['split', 'seed', 'method', 'KNO', 'UNK', 'H', 'ucAcc', 'NMI']]
ref['space'] = 'ref'
MET = ['KNO', 'UNK', 'H', 'ucAcc', 'NMI']
P = print
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

P('== 18-run means (and range of per-seed split means of H) ==')
allm = pd.concat([d[['split', 'seed', 'method', 'space'] + MET], ref])
for (sp, me), g in allm.groupby(['space', 'method'], sort=False):
    hs = g.groupby('seed').H.mean()
    P(f'{sp:4s} {me:11s} ' + ' '.join(f'{k}={g[k].mean():.3f}' for k in MET) + f'  H/seed {",".join(f"{v:.3f}" for v in hs)}')

P('\n== per split seed-mean (FUS) ==')
for me in ['B0', 'B1', 'B2', 'B3']:
    g = d[(d.space == 'FUS') & (d.method == me)].groupby('split')[MET].mean()
    P(me); P(g.round(3).to_string())
for me in ['E0p_native', 'R_FUS']:
    P(me); P(ref[ref.method == me].groupby('split')[MET].mean().round(3).to_string())

P('\n== diagnostics (FUS / E0p), 18-run means; per split seed means ==')
for sp in ['FUS', 'E0p']:
    b0 = d[(d.space == sp) & (d.method == 'B0')]
    P(f'[{sp}] purity {b0.purity.mean():.3f}  match_ok {b0.match_ok.sum()}/18  distinct unknown (T_adapt clusters) mean {b0.distinct_ad.mean():.2f} '
      f'(=3 in {(b0.distinct_ad == 3).sum()}/18)  w_mean {b0.w_mean.mean():.3f}  input scatter ratio {b0.sr_in.mean():.3f} eff.rank {b0.er_in.mean():.1f}')
    P(b0.groupby('split')[['purity', 'match_ok', 'distinct_ad', 'distinct_ev']].mean().round(3).to_string())
    P(' matched-cluster majority labels (vertex0,vertex1) per run: ' + '; '.join(f'{r.split}/{r.seed}:{r.match_maj}' for r in b0.itertuples()))
    for me in ['B0', 'B1', 'B2', 'B3']:
        g = d[(d.space == sp) & (d.method == me)]
        extra = ''
        if me != 'B0':
            extra = (f' agree_B0_ev {g.agree_B0_ev.mean():.3f} (min {g.agree_B0_ev.min():.3f}) fit_targets_ad {g.agree_tgt_ad.mean():.3f}'
                     f' scatter_out {g.sr_out.mean():.3f} (in {g.sr_in.mean():.3f}) effrank_out {g.er_out.mean():.2f}/{16}')
        if me == 'B2':
            extra += f' purity_final {g.purity_final.mean():.3f} match_ok_final {g.match_ok_final.sum()}/18'
        P(f'  {me}: distinct_ev mean {g.distinct_ev.mean():.2f} (=3 in {(g.distinct_ev == 3).sum()}/18){extra}')

P('\n== cluster composition per run (FUS, majority label:size of the 5 T_adapt clusters) ==')
for r in d[(d.space == 'FUS') & (d.method == 'B0')].itertuples():
    P(f'  {r.split} s{r.seed}: {r.clu_maj}  purity {r.purity:.3f} matched {r.match_maj}')

rng = np.random.default_rng(0)


def paired(a, b, lab, metric):
    x = a.set_index(['split', 'seed'])[metric]; y = b.set_index(['split', 'seed'])[metric]
    df = (x - y).dropna()
    ps = df.groupby(level=0).mean()
    bs = [ps.values[rng.integers(0, len(ps), len(ps))].mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    P(f'{lab:28s} {metric:5s} mean {df.mean():+.3f} CI [{lo:+.3f}, {hi:+.3f}] higher {(df > 1e-9).sum()}/{len(df)} lower {(df < -1e-9).sum()}/{len(df)}'
      f'  per-split {",".join(f"{v:+.2f}" for v in ps.values)}')


P('\n== paired differences (mean over 18 runs; bootstrap 95 % CI over 6 splits of per-split seed means; runs higher/lower) ==')
for sp in ['FUS', 'E0p']:
    G = lambda me: d[(d.space == sp) & (d.method == me)]
    for me in ['B1', 'B2', 'B3']:
        for mt in ['H', 'ucAcc', 'NMI', 'KNO', 'UNK']:
            paired(G(me), G('B0'), f'{sp} {me}-B0', mt)
    for me in ['B0', 'B1', 'B2', 'B3']:
        for rm in ['E0p_native', 'R_FUS']:
            for mt in ['H', 'ucAcc']:
                paired(G(me), ref[ref.method == rm], f'{sp} {me}-{rm}', mt)
