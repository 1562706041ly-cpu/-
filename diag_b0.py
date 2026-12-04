# EXPLORATORY diagnostic (cluster-etf). B0 only, FUS space: (a) oracle matching = matched known clusters chosen by
# T_adapt labels (DIAGNOSTIC ONLY, not deployable) to quantify the matching loss; (b) K sensitivity K=4,6,7 with the
# same label-free matching (2 best clusters known, rest unknown).
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
import cluster_etf as CE
import rescreen as RS
import da_common as DC

rows = []
for s in RS.SPLITS:
    for seed in CE.SEEDS:
        D = RS.load_e0p(s, seed); H = RS.load_hc(s)
        Fs, Fa, Fe = RS.build_space(D, H, 'FUS')
        lab = D['lab'].astype(bool); ys, ya, ye = D['y_src'], D['y_ad'], D['y_ev']
        mu = DC.class_centers(Fs[lab], ys[lab], 2)
        out = dict(split=s, seed=seed)
        for k in (4, 5, 6, 7):
            km = KMeans(k, n_init=CE.N_INIT, random_state=seed).fit(Fa)
            cost = 1 - mu @ DC.l2n(km.cluster_centers_).T
            r, c = linear_sum_assignment(cost)
            vm = np.arange(k) + 2; vm[c] = np.array(CE.KNOWN)[r]
            m = CE.evaluate(ye, vm[km.predict(Fe)])
            out.update({f'H_K{k}': m['H'], f'uc_K{k}': m['ucAcc'], f'KNO_K{k}': m['KNO']})
            if k == 5:   # oracle: cluster->known class by T_adapt label counts (diagnostic)
                W = np.array([[np.sum((km.labels_ == j) & (ya == cc)) for j in range(k)] for cc in CE.KNOWN])
                r, c = linear_sum_assignment(-W)
                vo = np.arange(k) + 2; vo[c] = np.array(CE.KNOWN)[r]
                m = CE.evaluate(ye, vo[km.predict(Fe)])
                out.update(H_oracle=m['H'], uc_oracle=m['ucAcc'], KNO_oracle=m['KNO'], UNK_oracle=m['UNK'])
                # source-centre cosine of the true healthy / impeller T_adapt clusters (why matching fails)
                Cn = DC.l2n(km.cluster_centers_)
                maj = np.array([np.bincount(ya[km.labels_ == j], minlength=5).argmax() for j in range(k)])
                for cc, nm in ((0, 'healthy'), (2, 'impeller'), (1, 'bearing')):
                    if (maj == cc).any():
                        out[f'cos_mu0_{nm}'] = float((Cn[maj == cc] @ mu[0]).max())
        rows.append(out)
import pandas as pd
d = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print('18-run means'); print(d.drop(columns=['split', 'seed']).mean().round(3).to_string())
print('\nper split seed means'); print(d.groupby('split')[['H_K5', 'H_oracle', 'KNO_oracle', 'UNK_oracle', 'uc_oracle', 'H_K4', 'H_K6', 'H_K7',
                                                        'cos_mu0_healthy', 'cos_mu0_impeller']].mean().round(3).to_string())
d.to_csv(f'{here}/diag_b0.csv', index=False)
