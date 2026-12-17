"""Collect per-run metrics (T_eval) of methods and baselines for the comparison figures -> runs_metrics.csv.
Sources (all already-reported results; nothing is re-trained):
  50 %: cmp-cs-v2/compare_cmp_v2.json (v1, v2, OSBP, DANN, DCC, PLA-CLM), cmp-cs-v1/compare_cmp_v1.json (OVANet, MFCL,
        E0', v1_noTA), v110/runs (v3 = RL-1, seeds 0-2)
  75 %: confirm75/runs (v1, v2, v3, seeds 0-2), baselines re-evaluated from the uploaded predictions exactly as eval_cmp75.py
  Paderborn: pu-results/compare_pu_v1.txt means only (no per-run file for the baselines)
"""
import csv, glob, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp75-eval')
import eval_cmp75 as E75                                # noqa: E402

M = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi')
rows = []


def add(task, method, key, ev):
    sp, s = key
    rows.append(dict(task=task, method=method, split=sp, seed=s, **{m: float(ev[m]) for m in M}))


def split_key(k):
    sp, s = k.rsplit('_s', 1)
    return sp, int(s)


c2 = json.load(open('/projects/sandbox/cmp-cs-v2/compare_cmp_v2.json'))['per_run']
for m, name in (('v1', 'v1'), ('v2', 'v2'), ('osbp', 'OSBP'), ('dann', 'DANN'), ('dcc', 'DCC'), ('placlm', 'PLA-CLM')):
    for k, ev in c2[m].items():
        add('50', name, split_key(k), ev)
c1 = json.load(open('/projects/sandbox/cmp-cs-v1/compare_cmp_v1.json'))['per_run']
for m, name in (('ovanet', 'OVANet'), ('mfcl', 'MFCL'), ('e0p', "E0'"), ('v1_noTA', 'v1_noTA')):
    for k, ev in c1[m].items():
        add('50', name, split_key(k), ev)
for p in glob.glob('/projects/sandbox/v110/runs/*.json'):
    d = json.load(open(p))
    if d['seed'] in (0, 1, 2):
        add('50', 'v3', (d['split'], d['seed']), d['RL-1']['final_eval'])
for p in glob.glob('/projects/sandbox/confirm75/runs/*.json'):
    d = json.load(open(p))
    if d['seed'] in (0, 1, 2):
        for m in ('v1', 'v2', 'v3'):
            add('75', m, (d['split'], d['seed']), d[m])
EV = E75.EV
for b, name in E75.BASE.items():
    for sp in EV.SPL:
        ye, pool, known, unknown = E75.split_truth75(sp)
        for s in (0, 1, 2):
            z = np.load(f'{E75.RUNS}/C75_{b}_{sp}_s{s}/pred_cmp.npz', allow_pickle=False)
            assert np.array_equal(np.asarray(z['pool_index_eval']), pool)
            ev = EV.evaluate_final(z['final'], ye, known, unknown, int(z['n_unknown_cat']), str(z['clu_status']))
            add('75', name, (sp, s), ev)
with open('/projects/sandbox/fig-cmp/runs_metrics.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['task', 'method', 'split', 'seed'] + list(M))
    w.writeheader(); w.writerows(rows)
import collections
print(collections.Counter((r['task'], r['method']) for r in rows))
for t in ('50', '75'):
    for m in sorted(set(r['method'] for r in rows if r['task'] == t)):
        v = [r['H'] for r in rows if r['task'] == t and r['method'] == m]
        print(t, m, len(v), round(float(np.mean(v)), 3))

# ---- cmp-feat (same-input baselines), appended
FE = {'osbp': 'OSBP(特征)', 'dann': 'DANN(特征)', 'dcc': 'DCC(特征)', 'ovanet': 'OVANet(特征)', 'msp': 'MSP(特征)', 'maha': 'MAHA(特征)'}
for p in glob.glob('/projects/sandbox/cmp-feat/runs/*.json'):
    d = json.load(open(p))
    for m, name in FE.items():
        r = d[m]
        rows.append(dict(task=r['task'], method=name, split=r['split'], seed=r['seed'], **{k: float(r[k]) for k in M}))
with open('/projects/sandbox/fig-cmp/runs_metrics.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['task', 'method', 'split', 'seed'] + list(M))
    w.writeheader(); w.writerows(rows)
print('with cmp-feat', len(rows))
