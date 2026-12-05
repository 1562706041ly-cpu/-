"""Post-hoc DESCRIPTIVE statistics (not registered, no verdicts): e_j vs tau, uses T_adapt labels."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
R = {(sp, s): json.load(open(f'runs/{sp}_s{s}.json')) for sp in SPL for s in (0, 1, 2)}
out = {}
for K in (5, 10, 15):
    e, unk = [], []
    for k, r in R.items():
        kk = r[f'K{K}']
        for q in range(K):
            e.append(kk['e'][q])
            unk.append(int(np.argmax(kk['composition'][q])) >= 2)
    e, unk = np.array(e), np.array(unk)
    taus = np.array([R[k]['tau_s'] for k in R for q in range(K)])
    d = dict(n_clusters=len(e), n_unkmaj=int(unk.sum()), max_e_over_tau=float((e / (1.5 * taus)).max()),
             frac_unkmaj_e_le_tau_s=float(np.mean(e[unk] <= taus[unk])),
             frac_knownmaj_e_le_tau_s=float(np.mean(e[~unk] <= taus[~unk])),
             auroc_e_unk=float(roc_auc_score(unk, e)), e_unk_median=float(np.median(e[unk])),
             e_known_median=float(np.median(e[~unk])))
    out[f'K{K}'] = d
    print(K, d)
json.dump(out, open('posthoc_e_vs_tau.json', 'w'), indent=1)
