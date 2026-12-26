"""r2a analysis (register_r2a.md). Gate by each candidate index -> Delta = gated clu - v2 clu; 48 units (seed mean)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in glob.glob('/projects/sandbox/r2/results_a/*.json')]; assert len(R) == 144
r1 = {(o['unit'], o['seed']): o for o in (json.load(open(f)) for f in glob.glob('/projects/sandbox/r1/results/*_X.json'))}
same = sum(all(abs(o['alpha'][a]['clu'] - r1[(o['unit'], o['seed'])]['alpha'][a]['clu']) < 1e-12 for a in o['alpha']) for o in R)
AL = ('0.0', '0.25', '0.5', '0.75', '1.0')
units = sorted(set(o['unit'] for o in R))
DS = {'pump': '100to', 'motor': '2000to', 'gearm': 'g3000to', 'hust': 'h40to'}
idx = {k: [i for i, u in enumerate(units) if u.startswith(p)] for k, p in DS.items()}
nanlast = lambda v: v if np.isfinite(v) else -1e9
RULES = {   # key(alpha record) -> value to MAXIMISE; ties -> smaller alpha
    'shift_pl (current gate)': lambda r: -r['shift_pl'],
    'n_groups fewer': lambda r: -r['n_groups'],
    'stab': lambda r: nanlast(r['stab']), 'sil': lambda r: nanlast(r['sil']), 'sep': lambda r: nanlast(r['sep']),
    'within lower': lambda r: nanlast(-r['within']),
    'n_groups then shift': lambda r: (-r['n_groups'], -r['shift_pl']),
    'shift then n_groups': lambda r: (-round(r['shift_pl'], 6), -r['n_groups']),
}
def pick(o, f):
    best = None
    for a in AL:
        k = f(o['alpha'][a])
        if best is None or k > best[0]: best = (k, a)
    return best[1]
def U(f):
    return np.array([np.mean([f(o) for o in R if o['unit'] == u]) for u in units])
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)
v2 = U(lambda o: o['v2']['acc_unknown_clu'])
L = [f'X rerun == r1 X (all alpha clu): {same}/144', 'v2 clu ' + ' '.join(f'{k} {v2[i].mean():.3f}' for k, i in idx.items())]
cur = None
for name, f in RULES.items():
    g = U(lambda o: o['alpha'][pick(o, f)]['clu']); d = g - v2; lo, hi = boot(d)
    per = {k: d[i].mean() for k, i in idx.items()}
    if cur is None: cur = d.mean()
    ok = all(v >= 0 for v in per.values()) and d.mean() > cur and name != 'shift_pl (current gate)'
    open_ = U(lambda o: float(pick(o, f) != '0.0'))
    L.append(f'{name:24s} Delta {d.mean():+.4f} [{lo:+.3f}, {hi:+.3f}] ' + ' '.join(f'{k} {v:+.3f}' for k, v in per.items())
             + f' | CNN on {open_.mean():.2f} | enters Q: {ok}')
orc = U(lambda o: max(o['alpha'][a]['clu'] for a in AL)) - v2
L.append(f'oracle Delta {orc.mean():+.3f} ' + ' '.join(f'{k} {orc[i].mean():+.3f}' for k, i in idx.items()))
for a in AL:
    d = U(lambda o: o['alpha'][a]['clu']) - v2
    L.append(f'fixed alpha {a}: ' + ' '.join(f'{k} {d[i].mean():+.3f}' for k, i in idx.items()))
open('summary_r2a.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
