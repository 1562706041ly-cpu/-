"""Round-0 check (method v1 only; no v4.1 arm is run). For 18 runs:
 (a) v41.method_v1_full(x~) T_adapt pseudo-labels == an independent re-trace of method v1's T_adapt decisions
     (v1_export.ot_k10 call order: rho_source, KMeans, energy_matrix, subsamples, match_OT, merge_unknown);
 (b) composition / vmap / group / e / every K10.OT.eval key == frozen v34-cs/runs json;
 (c) T_eval final predictions == cmp-cs-v1/method_v1_preds."""
import json
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41-cs')
import v41  # noqa: E402
from v41 import v33, v34, KMeans  # noqa: E402

rows = []
for sp in v41.SPL:
    d = v33.load(sp)
    Ss, Sa, Se = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    for seed in v41.SEEDS:
        res, final, info = v41.method_v1_full(Ss, Sa, Se, d, seed)
        # independent trace
        rho, _ = v34.rho_source(Ss, d, seed)
        km = KMeans(n_clusters=10, n_init=10, random_state=seed).fit(Sa)
        la = km.labels_
        P = [Ss[d['lab'] & (d['ys'] == k)] for k in d['known']]
        E, _ = v33.energy_matrix(Sa, la, 10, P, seed)
        sub = v34.subsamples(Sa, la, 10, seed)
        ot, _ = v34.match_OT(E, True)
        g, _ = v34.merge_unknown([q for q in range(10) if q not in ot], sub, rho)
        pa_ref = np.array([d['known'][ot[int(q)]] if int(q) in ot else 100 + g[int(q)] for q in la])
        js = json.load(open(f'/projects/sandbox/v34-cs/runs/{sp}_s{seed}.json'))['K10']
        cp = np.load(f'/projects/sandbox/cmp-cs-v1/method_v1_preds/{sp}_s{seed}/pred_cmp.npz')
        r = dict(split=sp, seed=seed,
                 adapt_pseudolabels_equal=bool(np.array_equal(info['pa'], pa_ref)),
                 composition_equal=res['diag']['composition'] == js['composition'],
                 vmap_equal=res['diag']['vmap'] == js['OT']['vmap'],
                 group_equal=res['diag']['group'] == js['OT']['group'],
                 e_equal=res['diag']['e'] == js['e'],
                 eval_all_keys_equal=all(res['eval'][k] == js['OT']['eval'][k] for k in js['OT']['eval']),
                 teval_preds_equal_cmp_v1=bool(np.array_equal(final, cp['final'])),
                 n_adapt=len(Sa))
        rows.append(r)
        print({k: v for k, v in r.items()}, flush=True)
ok = all(all(v for k, v in r.items() if k.endswith('equal') or k.endswith('cmp_v1')) for r in rows)
json.dump(dict(all_exact=ok, rows=rows), open('/projects/sandbox/v41-cs/check_round0.json', 'w'), indent=1)
print('ALL EXACT:', ok)
