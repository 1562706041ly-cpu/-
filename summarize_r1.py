"""r1 summary (register_r1.md section 4). base: pump / motor from ab-gpu/results (arm base), HUST from hust/confirm/gpu,
gearbox M from r1. Unit mean over seeds 0-2; 48 units; bootstrap 10000 rng(0)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in glob.glob('/projects/sandbox/r1/results/*.json')]
assert len(R) == 468
B = [o for o in (json.load(open(f)) for f in glob.glob('/projects/sandbox/ab-gpu/results/*.json')) if o['arm'] == 'base']
B += [json.load(open(f)) for f in glob.glob('/projects/sandbox/hust/confirm/gpu/*.json')]
B += [o for o in R if o['arm'] == 'base']
for o in B: o['arm'] = 'base'
A = [o for o in R if o['arm'] != 'base'] + B
units = sorted(set(o['unit'] for o in A))
DS = {'pump': '100to', 'motor': '2000to', 'gearm': 'g3000to', 'hust': 'h40to'}
idx = {k: [i for i, u in enumerate(units) if u.startswith(p)] for k, p in DS.items()}
def U(arm, f):
    out = []
    for u in units:
        v = [f(o) for o in A if o['unit'] == u and o['arm'] == arm]
        assert len(v) == 3, (arm, u, len(v)); out.append(np.mean(v))
    return np.array(out)
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)
v2 = U('base', lambda o: o['v2']['acc_unknown_clu'])
for a in ('P', 'D', 'X'):
    assert np.allclose(U(a, lambda o: o['v2']['acc_unknown_clu']), v2)
L = [f'v2 clu ' + ' '.join(f'{k} {v2[i].mean():.3f}' for k, i in idx.items())]
gb = U('base', lambda o: o['gated']['clu'])
cand = {}
for a in ('base', 'P', 'D', 'X'):
    g = U(a, lambda o: o['gated']['clu']); d = g - v2; lo, hi = boot(d)
    per = {k: d[i].mean() for k, i in idx.items()}
    c1, c2 = lo > 0, all(v >= -0.01 for v in per.values())
    s = f'  {a:4s} Delta {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] ' + ' '.join(f'{k} {v:+.3f}' for k, v in per.items())
    if a != 'base':
        db = g - gb; l2, h2 = boot(db); s += f' | vs base {db.mean():+.3f} [{l2:+.3f}, {h2:+.3f}]'
        if c1 and c2 and l2 > 0: cand[a] = d.mean()
    L.append(s + f'  cand {c1 and c2}')
L.append(f'  => selected: {max(cand, key=cand.get) if cand else None}')
L.append('== alpha = 1 (CNN only): clu / true shift, per dataset')
for a in ('base', 'P', 'D', 'X'):
    c = U(a, lambda o: o['alpha']['1.0']['clu']); s = U(a, lambda o: o['alpha']['1.0']['shift_true'])
    L.append(f'  {a:4s} ' + '  '.join(f'{k} {c[i].mean():.3f}/{s[i].mean():.2f}' for k, i in idx.items()))
L.append('== oracle (best alpha) and alpha*>0 share, CNN own H')
for a in ('base', 'P', 'D', 'X'):
    o_ = U(a, lambda o: max(v['clu'] for v in o['alpha'].values())); sh = U(a, lambda o: float(o['alpha_star'] > 0)); h = U(a, lambda o: o['plcat_own']['H'])
    L.append(f'  {a:4s} ' + '  '.join(f'{k} {o_[i].mean():.3f}/{sh[i].mean():.2f}/{h[i].mean():.3f}' for k, i in idx.items()))
open('summary_r1.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
