import json, glob, numpy as np
R = [json.load(open(f)) for f in glob.glob('/projects/sandbox/m2/runs/*.json')]; assert len(R) == 162
units = sorted(set(o['unit'] for o in R))
DS = {'pump': '100to', 'motor': '2000to', 'gearM': 'g3000to', 'hust': 'h40to', 'gearH': 'mcc5H'}
idx = {k: [i for i, u in enumerate(units) if u.startswith(p)] for k, p in DS.items()}
U = lambda f: np.array([np.nanmean([f(o) for o in R if o['unit'] == u]) for u in units])
I = np.random.default_rng(0).integers(0, len(units), (10000, len(units)))
L = []
v1 = U(lambda o: o['var']['v1']['acc_unknown_clu']); e1 = U(lambda o: abs(o['var']['v1']['n_unknown_cat'] - 3))
for c in ('M1', 'M2'):
    x = U(lambda o: o['var'][c]['acc_unknown_clu']); d = x - v1
    lo, hi = np.percentile(d[I].mean(1), [1.25, 98.75])
    per = {k: d[i].mean() for k, i in idx.items()}
    e = U(lambda o: abs(o['var'][c]['n_unknown_cat'] - 3))
    r = [lo > 0, all(v >= -0.01 for v in per.values()), e.mean() <= e1.mean()]
    L.append(f'{c}: clu - v1 {d.mean():+.3f} [97.5%: {lo:+.3f}, {hi:+.3f}]  ' + ' '.join(f'{k} {v:+.3f}' for k, v in per.items())
             + f' | |K-3| {e.mean():.2f} vs v1 {e1.mean():.2f} | rules {r} -> {"SELECTED" if all(r) else "not selected"}')
for c in ('v1', 'M1', 'M2'):
    L.append(f'  {c}: clu ' + ' '.join(f'{k} {U(lambda o: o["var"][c]["acc_unknown_clu"])[i].mean():.3f}' for k, i in idx.items())
             + ' | K_hat ' + ' '.join(f'{k} {U(lambda o: o["var"][c]["n_unknown_cat"])[i].mean():.2f}' for k, i in idx.items())
             + ' | over/under ' + ' '.join(f'{k} {U(lambda o: float(o["var"][c]["n_unknown_cat"] > 3))[i].mean():.2f}/{U(lambda o: float(o["var"][c]["n_unknown_cat"] < 3))[i].mean():.2f}' for k, i in idx.items())
             + ' | ARI ' + f'{np.nanmean(U(lambda o: o["var"][c]["ari_true"])):.3f}' + f' | groups/true {U(lambda o: o["var"][c]["groups_per_true"]).mean():.2f}')
g = np.array([o['M2']['gamma_s'] for o in R])
L.append(f'M2 diag: gamma_s=0 share {np.mean(g == 0):.2f}, gamma median {np.median(g):.3f}; isolated share {np.mean([o["M2"].get("isolated_share", np.nan) for o in R]):.2f}; '
         f'largest component mean {np.mean([o["M2"]["largest_component"] for o in R]):.2f}; transitive share {np.mean([o["M2"]["transitive_share"] for o in R]):.2f}; '
         f'groups before/after {np.mean([o["M2"]["n_groups_before"] for o in R]):.2f}/{np.mean([o["M2"]["n_groups_after"] for o in R]):.2f}; '
         f'mean degree src/tgt {np.mean([o["M2"]["src_mean_deg"] for o in R]):.2f}/{np.nanmean([o["M2"].get("tgt_mean_deg", np.nan) for o in R]):.2f}')
open('summary_m2.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
