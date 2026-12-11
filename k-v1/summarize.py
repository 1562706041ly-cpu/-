import json, sys, numpy as np
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
import evaluate_cmp as EV
R = {(sp, s): json.load(open(f'/projects/sandbox/k-v1/runs/{sp}_s{s}.json')) for sp in EV.SPL for s in EV.SEEDS}
L = []
P = lambda *a: L.append(' '.join(str(x) for x in a))
P('repro K=10 exact in all 18 runs:', all(r['repro_k10_exact'] for r in R.values()))
P('== fixed K curve (descriptive): mean over 18 runs ==')
P('K | ' + ' | '.join(EV.METRICS) + ' | n_unknown_cat | stability ARI')
for K in ('6', '8', '10', '12', '15', '20'):
    e = [r['fixed'][K]['eval'] for r in R.values()]
    P(K, '|', ' | '.join(f'{np.mean([x[m] for x in e]):.3f}' for m in EV.METRICS), '|',
      f"{np.mean([r['fixed'][K]['info']['n_unknown_cat'] for r in R.values()]):.2f}", '|', f"{np.mean([r['stab'][K] for r in R.values()]):.3f}")
arms = {'K10': {q: r['fixed']['10']['eval'] for q, r in R.items()},
        'R-stab': {q: r['stab_eval'] for q, r in R.items()},
        'R-merge': {q: r['merge']['eval'] for q, r in R.items()}}
P('== rules: mean over 18 runs ==')
for k, A in arms.items():
    P(k, '|', ' | '.join(f'{m} {np.mean([A[q][m] for q in A]):.3f}' for m in EV.METRICS))
P('R-stab chosen K per run:', {f'{q[0]}_s{q[1]}': r['stab_K'] for q, r in R.items()})
P('R-merge clusters after premerge (from K=20):', {f'{q[0]}_s{q[1]}': r['merge']['info']['K_after_premerge'] for q, r in R.items()},
  'degenerate:', sum(bool(r['merge']['info'].get('degenerate')) for r in R.values()))
P('== judgement: rule - K10 (H), non-inferiority margin 0.03 (lower bound > -0.03) ==')
res = {}
for k in ('R-stab', 'R-merge'):
    for m in ('H', 'acc_unknown_clu'):
        c = EV.compare(arms[k], arms['K10'], m)
        res[f'{k}-{m}'] = c
        v = ('不差于 K = 10' if c['lo'] > -0.03 else '未达到非劣') if m == 'H' else '描述'
        P(f'{k} - K10 {m}: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] >0/=0/<0 {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} '
          f'per-split {[round(x, 3) for x in c["per_split"]]} -> {v}')
open('/projects/sandbox/k-v1/summary_kv1.txt', 'w').write('\n'.join(L) + '\n')
json.dump(res, open('/projects/sandbox/k-v1/summary_kv1.json', 'w'), indent=1)
print('\n'.join(L))
