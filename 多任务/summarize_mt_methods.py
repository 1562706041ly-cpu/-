import glob, json, numpy as np
R = {}
for p in glob.glob('runs/*.json'):
    d = json.load(open(p)); R[(d['task'], d['split'], d['seed'])] = d
for p in glob.glob('/projects/sandbox/v110/runs/*.json'):          # 100to50 (dev): v1/v2 from v41 runs, v3 from v110
    d = json.load(open(p)); R[('100to50', d['split'], d['seed'])] = dict(v3=d['RL-1']['final_eval'])
for p in glob.glob('/projects/sandbox/v41r-cs/runs/*.json') + glob.glob('/projects/sandbox/v41-cs/runs/*.json'):
    d = json.load(open(p)); k = ('100to50', d['split'], d['seed'])
    R.setdefault(k, {}).update(v1=d['round0']['eval'], v2=d['PL-cat']['final_eval'])
for p in glob.glob('/projects/sandbox/confirm75/runs/*.json'):
    d = json.load(open(p)); R[('100to75', d['split'], d['seed'])] = d
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
out, L = {}, ['task      n  | v1 acc_k rec_u H clu | v2 H clu | v3 H clu | v2-v1 H [CI] | v3-v2 H [CI]']
for t in ('100to50', '100to75', '50to100', '75to100', '50to75', '75to50'):
    ks = [k for k in R if k[0] == t and all(m in R[k] for m in ('v1', 'v2', 'v3'))]
    m = {v: {q: float(np.mean([R[k][v][q] for k in ks])) for q in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')} for v in ('v1', 'v2', 'v3')}
    c = {}
    for a, b in (('v2', 'v1'), ('v3', 'v2')):
        ps = [np.mean([R[k][a]['H'] - R[k][b]['H'] for k in ks if k[1] == sp]) for sp in SPL]
        lo, hi = boot(ps); c[f'{a}-{b}'] = (float(np.mean(ps)), lo, hi)
    out[t] = dict(n=len(ks), means=m, cmp=c)
    L.append(f"{t:9s} {len(ks):3d} | {m['v1']['acc_known']:.3f} {m['v1']['rec_unknown']:.3f} {m['v1']['H']:.3f} {m['v1']['acc_unknown_clu']:.3f} | "
             f"{m['v2']['H']:.3f} {m['v2']['acc_unknown_clu']:.3f} | {m['v3']['H']:.3f} {m['v3']['acc_unknown_clu']:.3f} | "
             + ' | '.join(f'{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]' for v in c.values()))
json.dump(out, open('summary_mt_methods.json', 'w'), indent=1); open('summary_mt_methods.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
