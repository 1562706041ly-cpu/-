"""r2u summary (register_r2u.md section 5-7). 48 units, seed mean, paired bootstrap (same indices) 10000 rng(0)."""
import json, glob, numpy as np
U_ = [json.load(open(f)) for f in glob.glob('/projects/sandbox/r2/results_u/*.json')]; assert len(U_) == 144
assert all(o['lam'] == 30.0 and o['steps'] == 1000 for o in U_)
X_ = [json.load(open(f)) for f in glob.glob('/projects/sandbox/r2/results_a/*.json')]
B = [o for o in (json.load(open(f)) for f in glob.glob('/projects/sandbox/ab-gpu/results/*.json')) if o['arm'] == 'base']
B += [json.load(open(f)) for f in glob.glob('/projects/sandbox/hust/confirm/gpu/*.json')]
B += [o for o in (json.load(open(f)) for f in glob.glob('/projects/sandbox/r1/results/*.json')) if o['arm'] == 'base']
AL = ('0.0', '0.25', '0.5', '0.75', '1.0')
units = sorted(set(o['unit'] for o in U_))
DS = {'pump': '100to', 'motor': '2000to', 'gearm': 'g3000to', 'hust': 'h40to'}
idx = {k: [i for i, u in enumerate(units) if u.startswith(p)] for k, p in DS.items()}
def U(S, f):
    out = []
    for u in units:
        v = [f(o) for o in S if o['unit'] == u]; assert len(v) == 3, (u, len(v)); out.append(np.mean(v))
    return np.array(out)
gate = lambda o: o['alpha'][str(min((0.0, .25, .5, .75, 1.0), key=lambda a: (o['alpha'][str(a)]['shift_pl'], a)))]['clu']
v2 = U(U_, lambda o: o['v2']['acc_unknown_clu'])
assert np.allclose(v2, U(X_, lambda o: o['v2']['acc_unknown_clu'])) and np.allclose(v2, U(B, lambda o: o['v2']['acc_unknown_clu']))
gU, gX, gB = U(U_, gate), U(X_, gate), U(B, lambda o: o['gated']['clu'])
rng = np.random.default_rng(0); I = rng.integers(0, 48, (10000, 48))
ci = lambda d: (d.mean(), np.percentile(d[I].mean(1), 2.5), np.percentile(d[I].mean(1), 97.5))
L = []
r1 = ci(gU - v2); r3 = ci(gU - gX); r4 = ci(gU - gB)
per = {k: (gU - v2)[i].mean() for k, i in idx.items()}
c = [r1[1] > 0, all(v >= -0.01 for v in per.values()), r3[1] > 0, r4[1] > 0]
L.append('== registered rule (gated unknown-clustering accuracy)')
L.append(f'  (1) XU - v2   {r1[0]:+.3f} [{r1[1]:+.3f}, {r1[2]:+.3f}]  -> {c[0]}')
L.append(f'  (2) per dataset XU - v2: ' + ' '.join(f'{k} {v:+.3f}' for k, v in per.items()) + f'  -> {c[1]}')
L.append(f'  (3) XU - X    {r3[0]:+.3f} [{r3[1]:+.3f}, {r3[2]:+.3f}]  -> {c[2]}')
L.append(f'  (4) XU - base {r4[0]:+.3f} [{r4[1]:+.3f}, {r4[2]:+.3f}]  -> {c[3]}')
L.append(f'  => SELECTED: {all(c)}')
L.append('  per dataset XU - X: ' + ' '.join(f'{k} {(gU - gX)[i].mean():+.3f}' for k, i in idx.items()))
L.append('== Q1: CNN only (alpha = 1), clu XU vs X')
a1U, a1X = U(U_, lambda o: o['alpha']['1.0']['clu']), U(X_, lambda o: o['alpha']['1.0']['clu'])
r = ci(a1U - a1X); L.append(f'  XU - X {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]  ' + ' '.join(f'{k} {a1X[i].mean():.3f}->{a1U[i].mean():.3f}' for k, i in idx.items()))
hU, hX = U(U_, lambda o: o['plcat_own']['H']), U(X_, lambda o: o['plcat_own']['H'])
L.append('  CNN own H: ' + ' '.join(f'{k} {hX[i].mean():.3f}->{hU[i].mean():.3f}' for k, i in idx.items()))
L.append('== Q2: oracle (best alpha) - v2')
oU, oX = U(U_, lambda o: max(o['alpha'][a]['clu'] for a in AL)) - v2, U(X_, lambda o: max(o['alpha'][a]['clu'] for a in AL)) - v2
r = ci(oU - oX); L.append(f'  XU {oU.mean():+.3f}  X {oX.mean():+.3f}  diff {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]  ' + ' '.join(f'{k} {oX[i].mean():+.3f}->{oU[i].mean():+.3f}' for k, i in idx.items()))
L.append('== fixed alpha XU - v2 (X - v2 in brackets)')
for a in AL:
    dU, dX = U(U_, lambda o: o['alpha'][a]['clu']) - v2, U(X_, lambda o: o['alpha'][a]['clu']) - v2
    L.append(f'  a{a}: ' + ' '.join(f'{k} {dU[i].mean():+.3f} ({dX[i].mean():+.3f})' for k, i in idx.items()))
L.append('== mechanics')
sU, sX = U(U_, lambda o: o['alpha']['1.0']['shift_true']), U(X_, lambda o: o['alpha']['1.0']['shift_true'])
L.append('  CNN shift: ' + ' '.join(f'{k} {sX[i].mean():.2f}->{sU[i].mean():.2f}' for k, i in idx.items()))
on = U(U_, lambda o: float(min((0.0, .25, .5, .75, 1.0), key=lambda a: (o['alpha'][str(a)]['shift_pl'], a)) > 0))
L.append('  gate opens CNN: ' + ' '.join(f'{k} {on[i].mean():.2f}' for k, i in idx.items()))
gr = U(U_, lambda o: np.mean([x for r in o['U']['rounds'] for x in r['rgrad']]) if o['U']['ok'] else np.nan)
L.append('  R_grad mean: ' + ' '.join(f'{k} {np.nanmean(gr[i]):.3f}' for k, i in idx.items()))
ari = U(U_, lambda o: o['ari_hand']['1.0'])
L.append('  ARI(hand groups, CNN-only groups): ' + ' '.join(f'{k} {np.nanmean(ari[i]):.2f}' for k, i in idx.items()))
open('summary_r2u.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
