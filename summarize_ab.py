"""ab summary (register_ab.md section 4). Unit = (unit, arm), mean over seeds 0-2; 24 units; bootstrap 10000 rng(0)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('/projects/sandbox/ab-gpu/results/*.json'))]
assert len(R) == 288
ARMS = ('base', 'S', 'M', 'SM'); AL = ('0.0', '0.25', '0.5', '0.75', '1.0')
units = sorted(set(o['unit'] for o in R), key=lambda u: (not u.startswith('100'), u))
pump = [i for i, u in enumerate(units) if u.startswith('100')]; mot = [i for i, u in enumerate(units) if u.startswith('2000')]
def U(arm, f):
    return np.array([np.mean([f(o) for o in R if o['unit'] == u and o['arm'] == arm]) for u in units])
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
L = []
v2 = U('base', lambda o: o['v2']['acc_unknown_clu'])
for a in ARMS[1:]:
    assert np.allclose(U(a, lambda o: o['v2']['acc_unknown_clu']), v2)
L.append(f'v2 clu: pump {v2[pump].mean():.3f}  motor {v2[mot].mean():.3f}')
cand = {}
L.append('== registered rule: Delta = gated clu - v2 clu')
for a in ARMS:
    d = U(a, lambda o: o['gated']['clu']) - v2; lo, hi = boot(d)
    c1, c2, c3 = lo > 0, d[pump].mean() > 0, d[mot].mean() >= -0.01
    L.append(f'  {a:4s} all {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  pump {d[pump].mean():+.3f}  motor {d[mot].mean():+.3f}  '
             f'rules {c1} {c2} {c3} -> {"CANDIDATE" if c1 and c2 and c3 else "-"}')
    if c1 and c2 and c3: cand[a] = d.mean()
pick = max(cand, key=cand.get) if cand else None
L.append(f'  => selected: {pick}')
L.append('== descriptive: clu at fixed alpha (pump / motor)')
for a in ARMS:
    L.append(f'  {a:4s} ' + '  '.join(f'a{al} {U(a, lambda o: o["alpha"][al]["clu"])[pump].mean():.3f}/{U(a, lambda o: o["alpha"][al]["clu"])[mot].mean():.3f}' for al in AL)
             + f'  | gated {U(a, lambda o: o["gated"]["clu"])[pump].mean():.3f}/{U(a, lambda o: o["gated"]["clu"])[mot].mean():.3f}'
             + f'  oracle {U(a, lambda o: max(o["alpha"][al]["clu"] for al in AL))[pump].mean():.3f}/{U(a, lambda o: max(o["alpha"][al]["clu"] for al in AL))[mot].mean():.3f}')
L.append('== descriptive: true cross-speed shift at alpha=1 (CNN only) and alpha=0 (pump / motor)')
for a in ARMS:
    s1 = U(a, lambda o: o['alpha']['1.0']['shift_true']); s0 = U(a, lambda o: o['alpha']['0.0']['shift_true'])
    L.append(f'  {a:4s} a1 {s1[pump].mean():.3f}/{s1[mot].mean():.3f}   a0 {s0[pump].mean():.3f}/{s0[mot].mean():.3f}')
L.append('== descriptive: PLcat own H, alpha* = 1 share, n_groups gated (pump / motor)')
for a in ARMS:
    h = U(a, lambda o: o['plcat_own']['H']); s = U(a, lambda o: float(o['alpha_star'] > 0)); g = U(a, lambda o: o['gated']['n_groups'])
    L.append(f'  {a:4s} H {h[pump].mean():.3f}/{h[mot].mean():.3f}  alpha*>0 {s[pump].mean():.2f}/{s[mot].mean():.2f}  groups {g[pump].mean():.2f}/{g[mot].mean():.2f}')
v2h = U('base', lambda o: o['v2']['H']); L.append(f'  v2 H {v2h[pump].mean():.3f}/{v2h[mot].mean():.3f}')
L.append('== pairwise (gated clu), 24 units')
for a in ('S', 'M', 'SM'):
    d = U(a, lambda o: o['gated']['clu']) - U('base', lambda o: o['gated']['clu']); lo, hi = boot(d)
    L.append(f'  {a} - base: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
open('summary_ab.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
