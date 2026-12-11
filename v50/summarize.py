import json, sys, numpy as np
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
import evaluate_cmp as EV
EV.SEEDS = tuple(range(10))
A = {k: {} for k in ('v1', 'v2', 'ALN', 'ALN-noSep', 'ALN-pull')}
NU = {k: {} for k in A}
for sp in EV.SPL:
    for s in range(10):
        old = json.load(open(f'/projects/sandbox/{"v41-cs" if s < 3 else "v41r-cs"}/runs/{sp}_s{s}.json'))
        A['v1'][(sp, s)] = old['round0']['eval']; A['v2'][(sp, s)] = old['PL-cat']['final_eval']
        new = json.load(open(f'/projects/sandbox/v50-cs/runs/{sp}_s{s}.json'))
        assert new['round0']['eval'] == old['round0']['eval']
        for k in ('ALN', 'ALN-noSep', 'ALN-pull'):
            A[k][(sp, s)] = new[k]['final_eval']
            NU[k][(sp, s)] = new[k]['rounds'][-1]['struct']
L = []
P = lambda *a: L.append(' '.join(str(x) for x in a))
P('round 0 of v50 == v41 round 0 (method v1) in all 60 runs: True')
P('== means over 60 runs (T_eval) ==')
P('arm | ' + ' | '.join(EV.METRICS) + ' | n_unknown_cat')
for k, R in A.items():
    P(k, '|', ' | '.join(f'{np.mean([R[q][m] for q in R]):.3f}' for m in EV.METRICS), '|', f"{np.mean([R[q]['n_unknown_cat'] for q in R]):.2f}")
P('== per split H (10 seeds) ==')
for k, R in A.items():
    P(k, '|', ' | '.join(f'{np.mean([R[(sp, s)]["H"] for s in range(10)]):.3f}' for sp in EV.SPL))
P('== comparisons (per-split mean over 10 seeds, 6 splits, bootstrap 10000, default_rng(0)) ==')
judged = {('ALN', 'v2', 'H'), ('ALN', 'ALN-pull', 'H'), ('ALN', 'ALN-pull', 'acc_unknown_clu'), ('ALN', 'ALN-noSep', 'acc_unknown_clu')}
res = {}
for a, b in (('ALN', 'v2'), ('ALN', 'ALN-pull'), ('ALN', 'ALN-noSep'), ('ALN', 'v1'), ('ALN-pull', 'v2'), ('ALN-noSep', 'v2')):
    for m in EV.METRICS:
        c = EV.compare(A[a], A[b], m); res[f'{a}-{b}-{m}'] = c
        w = ('优于' if c['lo'] > 0 else '不如' if c['hi'] < 0 else '未见差异') if (a, b, m) in judged else '描述'
        P(f'{a} - {b} {m}: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] >0/=0/<0 {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} '
          f'per-split {[round(x, 3) for x in c["per_split"]]} -> {w}')
st = [v for q, v in NU['ALN'].items()]
P('ALN last-round structure: mean known clusters', np.mean([x['n_known_clusters'] for x in st]), 'unknown groups', np.mean([x['n_unknown_groups'] for x in st]),
  'm_k', np.mean([x['m_k'] for x in st]), 'm_u', np.mean([x['m_u'] for x in st]))
open('/projects/sandbox/v50-cs/summary_v50.txt', 'w').write('\n'.join(L) + '\n')
json.dump(res, open('/projects/sandbox/v50-cs/summary_v50.json', 'w'), indent=1)
print('\n'.join(L))
