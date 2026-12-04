"""Step 3: redundancy rule of the frozen list (section 3).
Spearman |rho| > 0.95 on SOURCE (100 %) windows only, all 2560 pool windows, no labels.
Greedy in list order (item order, then channel ch1, ch2, ch4, ch5; kurtogram band before ISO band;
cross-channel g last): a feature is dropped if |rho| > 0.95 with any already KEPT lower-numbered feature.
"""
import json
import numpy as np
from scipy import stats
from common import *

z = np.load(f'{ROOT}/features_cs_v1.npz')
F, names = z['F'], z['names']
src = z['domain'] == '100'
Fs = F[src]
rho, _ = stats.spearmanr(Fs)
rho = np.nan_to_num(rho, nan=0.0)
const = [str(names[j]) for j in range(F.shape[1]) if np.unique(Fs[:, j]).size == 1]
kept, dropped = [], {}
for j in range(F.shape[1]):
    hit = [i for i in kept if abs(rho[i, j]) > 0.95]
    if hit:
        i = max(hit, key=lambda i: abs(rho[i, j]))
        dropped[str(names[j])] = dict(by=str(names[i]), rho=float(rho[i, j]))
    else:
        kept.append(j)
out = dict(rule='Spearman |rho|>0.95 on source (100 %) windows, greedy, keep lower-numbered',
           n_source_windows=int(src.sum()), n_features=int(F.shape[1]), n_kept=len(kept),
           kept=[str(names[j]) for j in kept], dropped=dropped, constant_on_source=const,
           features_sha256=sha256(f'{ROOT}/features_cs_v1.npz'))
json.dump(out, open(f'{ROOT}/kept_features_cs_v1.json', 'w'), indent=1)
print(len(kept), 'kept of', F.shape[1])
for k, v in dropped.items():
    print(f'  drop {k:28s} by {v["by"]:28s} rho={v["rho"]:.3f}')
print('constant:', const)
