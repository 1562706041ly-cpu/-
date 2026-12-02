# EXPLORATORY. V2/V3 refresh trajectories (T_adapt routing and its true class composition; labels = diagnostics only).
import os, json
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
SPLITS = ['C1_f1', 'C1_f3', 'C2_f1', 'C2_f3', 'C3_f1', 'C3_f3']
out = {}
for v in ('v2', 'v3'):
    agg = []
    print(f'\n===== {v}: per refresh, T_adapt (K/U/unc = reliable known / reliable unknown / uncertain) =====')
    for s in SPLITS:
        R = json.load(open(f'{here}/../runs/{v}_{s}.json'))['refresh']
        print(f'-- {s}  (n T_adapt = {R[0]["n_ad"]}, true known {R[0]["ad_true_known"]})')
        print(' step  t      r    K/U/unc        K mix (class:n)                 U mix (class:n)            precK precU impK AUROC head/enc')
        rows = []
        for r in R:
            mk, mu = {int(k): v_ for k, v_ in r['mixK_ad_EVAL_ONLY'].items()}, {int(k): v_ for k, v_ in r['mixU_ad_EVAL_ONLY'].items()}
            nK, nU = sum(mk.values()), sum(mu.values())
            pK = (mk.get(0, 0) + mk.get(1, 0)) / nK if nK else np.nan
            pU = 1 - (mu.get(0, 0) + mu.get(1, 0)) / nU if nU else np.nan
            row = dict(step=r['step'], t=r['t'], r=r['r'], K=r['ad_routed'][0], U=r['ad_routed'][1], unc=r['ad_routed'][2],
                       n_ad=r['n_ad'], true_known=r['ad_true_known'], precK=pK, precU=pU, impK=mk.get(2, 0),
                       auroc_head=r['auroc_head_ad_EVAL_ONLY'], auroc_enc=r['auroc_enc_ad_EVAL_ONLY'], mixK=mk, mixU=mu,
                       src_routed=r['src_routed'], src_mixK=r['mixK_src_EVAL_ONLY'], src_mixU=r['mixU_src_EVAL_ONLY'])
            rows.append(row)
            print(f" {row['step']:4d} {row['t']:+.3f} {'' if r['r'] is None else round(r['r'], 2)!s:4s} {row['K']:3d}/{row['U']:3d}/{row['unc']:3d}  "
                  f"{str(mk):30s} {str(mu):28s} {pK:.2f}  {pU:.2f}  {row['impK']:3d}  {row['auroc_head']:.2f}/{row['auroc_enc']:.2f}")
        agg.append(rows)
        out[f'{v}_{s}'] = rows
    imp_tot = sum(int((np.load(f'{here}/../runs/{v}_{s}.npz')['y_ad'] == 2).sum()) for s in SPLITS)
    print(f'impeller windows in T_adapt, all splits: {imp_tot}')
    print(f'== {v}: mean over the 6 splits, per refresh index')
    print(' idx  frac K  frac U  frac unc  true known share  precK  precU  impeller-in-K/impeller  AUROC head  AUROC enc')
    for i in range(len(agg[0])):
        g = lambda k: np.nanmean([a[i][k] for a in agg])
        fr = lambda k: np.mean([a[i][k] / a[i]['n_ad'] for a in agg])
        print(f" {i:3d}  {fr('K'):.2f}    {fr('U'):.2f}    {fr('unc'):.2f}      {np.mean([a[i]['true_known'] / a[i]['n_ad'] for a in agg]):.2f}            "
              f"{g('precK'):.2f}   {g('precU'):.2f}   {sum(a[i]['impK'] for a in agg):4d}                    {g('auroc_head'):.2f}        {g('auroc_enc'):.2f}")
os.makedirs(f'{here}/../results', exist_ok=True)
json.dump(out, open(f'{here}/../results/refresh.json', 'w'), indent=1, default=float)
