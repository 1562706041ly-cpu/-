"""Post-hoc diagnostics (NOT pre-registered; written after seeing baseline_cs_v1.json).
(i) centred cosine alignment: (source class mean - source mean) vs (T_adapt class mean - T_adapt mean)
(ii) NMI(cluster, installation) vs NMI(cluster, class) on T_adapt, oracle K = 5
(iii) matching with centred cosine (cluster centroid - T_adapt mean vs prototype - source mean)
(iv) cluster x class table for one split.
"""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi
import baseline as B
from common import *

z = np.load(f'{ROOT}/features_cs_v1.npz')
INST = z['installation']
out = {}
subs = B.subsets()
for v in ('full', 'R_only', 'A_only', 'abl1_short', 'abl2_order'):
    for cname in ('none', 'coral'):
        agg = []
        for sp in B.SPL:
            s = np.load(f'{SPLITS}/cs_{sp}.npz')
            si, ti = s['meta_src']['pool_index'], s['meta_tgt']['pool_index']
            ys, lab, yt, part = s['y_src'], s['lab_src'], s['y_tgt'], s['part_tgt']
            known, unknown = list(s['known_labels']), list(s['unknown_labels'])
            ta, te = ti[part == 0], ti[part == 1]
            ya, ye = yt[part == 0], yt[part == 1]
            Xs, Xa, Xe = B.prepare(subs[v], si, ta, te, True)
            if cname == 'coral':
                Xa, Xe = B.coral(Xs, Xa, Xe)
            ms, ma = Xs.mean(0), Xa.mean(0)
            proto = np.stack([Xs[lab & (ys == k)].mean(0) for k in known])
            cc = [B.cos(proto[i] - ms, Xa[ya == k].mean(0) - ma) for i, k in enumerate(known)]
            r = dict(ccos_k0=cc[0], ccos_k1=cc[1])
            ni, nc, H, ak, ru, mc = [], [], [], [], [], []
            for seed in B.SEEDS:
                km = KMeans(5, n_init=10, random_state=seed).fit(Xa)
                la, cent = km.labels_, km.cluster_centers_
                ni.append(nmi(INST[ta], la))
                nc.append(nmi(ya, la))
                cost = np.array([[1 - B.cos(c - ma, p - ms) for p in proto] for c in cent])
                rr, ci = linear_sum_assignment(cost)
                m = {int(a): int(known[b]) for a, b in zip(rr, ci)}
                e = B.evaluate(cent, la, Xe, ye, m, known, unknown)
                H.append(e['H']); ak.append(e['acc_known']); ru.append(e['rec_unknown'])
                maj = [np.bincount(ya[la == q], minlength=5).argmax() for q in range(5)]
                mc.append(sum(maj[q] == k for q, k in m.items()))
                if v == 'full' and cname == 'none' and sp == 'C1_folda' and seed == 0:
                    tab = [[int(np.sum((la == q) & (ya == c))) for c in range(5)] for q in range(5)]
                    out['table_full_none_C1_folda_seed0'] = dict(rows='cluster', cols=list(s['class_names']),
                                                                 counts=tab, deploy_map=m)
            r.update(nmi_inst=float(np.mean(ni)), nmi_class=float(np.mean(nc)), centred_H=float(np.mean(H)),
                     centred_acc_known=float(np.mean(ak)), centred_rec_unknown=float(np.mean(ru)),
                     centred_match_correct=float(np.mean(mc)))
            agg.append(r)
        keys = agg[0].keys()
        out[f'{v}|{cname}'] = {k: [float(a[k]) for a in agg] for k in keys}
        print(f'{v}|{cname}: ' + ', '.join(f'{k} {np.mean(out[f"{v}|{cname}"][k]):.3f}' for k in keys), flush=True)
json.dump(out, open(f'{ROOT}/diag_posthoc_cs_v1.json', 'w'), indent=1)
print(json.dumps(out['table_full_none_C1_folda_seed0']))
