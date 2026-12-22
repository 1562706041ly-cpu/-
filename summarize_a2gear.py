"""a2-gear summary (register section 4). Unit = (target, split); 12 units; bootstrap 10000 rng(0)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('/projects/sandbox/mcc5/runs_a2gear/*.json'))]
assert len(R) == 120
units = [(t, sp) for t in (1000, 2000) for sp in ('G0', 'G1', 'G2', 'G3', 'G4', 'G5')]
M = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi', 'n_unknown_cat')
def U(arm, m, seeds):
    return np.array([np.mean([float(o[arm][m]) for o in R if (o['target'], o['split']) == u and o['seed'] in seeds]) for u in units])
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
V = lambda lo, hi: '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
S3, S10 = range(3), range(10)
L = []
for tgt in (1000, 2000, 'all'):
    i = [k for k, u in enumerate(units) if tgt == 'all' or u[0] == tgt]
    L.append(f'== 3000 -> {tgt}')
    for arm, s in (('v1', S10), ('v2', S10), ('v2', S3), ('A-hand', S3), ('A-cat', S3), ('A2', S3)):
        L.append(f"  {arm:6s} seeds {len(s):2d}: " + '  '.join(f'{m} {U(arm, m, s)[i].mean():.3f}' for m in M))
L.append('== MAIN: acc_unknown_clu A2 - v2 (seeds 0-2, 12 units)')
d = U('A2', 'acc_unknown_clu', S3) - U('v2', 'acc_unknown_clu', S3); lo, hi = boot(d)
L.append(f'  {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {V(lo, hi)}  per unit: ' + ' '.join(f'{x:+.2f}' for x in d))
L.append('== secondary / descriptive')
for a, b, m, s in (('A2', 'A-cat', 'acc_unknown_clu', S3), ('A-cat', 'v2', 'acc_unknown_clu', S3), ('A-hand', 'v2', 'acc_unknown_clu', S3),
                   ('A2', 'v2', 'nmi', S3), ('v2', 'v1', 'H', S10), ('v2', 'v1', 'acc_unknown_clu', S10)):
    d = U(a, m, s) - U(b, m, s); lo, hi = boot(d)
    L.append(f'  {m} {a} - {b} (seeds {len(s)}): {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {V(lo, hi)}')
C = [o for o in R if o['seed'] <= 2]
uc = np.array([o['A2_choice']['use_cat'] for o in C])
gain = np.array([o['A-cat']['acc_unknown_clu'] - o['A-hand']['acc_unknown_clu'] for o in C])
L.append(f'  A2 chose cat in {uc.mean():.2f} of 36 runs; cat better than hand in {np.mean(gain > 0):.2f}; '
         f'choice correct (sign) {np.mean((gain > 0) == uc):.2f}; ties g_cat == g_hand {np.mean([o["A2_choice"]["g_cat"] == o["A2_choice"]["g_hand"] for o in C]):.2f}')
L.append('  A-hand == v2 exactly (clu) in %d / 36 runs' % sum(o['A-hand']['acc_unknown_clu'] == o['v2']['acc_unknown_clu'] for o in C))
L.append('  per-split clu v2 / A-cat / A2: ' + ' '.join(f'{u[0]}{u[1]} {x:.2f}/{y:.2f}/{z:.2f}' for u, x, y, z in
         zip(units, U('v2', 'acc_unknown_clu', S3), U('A-cat', 'acc_unknown_clu', S3), U('A2', 'acc_unknown_clu', S3))))
open('/projects/sandbox/mcc5/summary_a2gear.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
