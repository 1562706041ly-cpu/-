"""ac-motor confirmation summary (register section 5). Unit = (target, split); 12 units; bootstrap 10000 rng(0)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('/projects/sandbox/motor/runs_confirm/*.json'))]
assert len(R) == 120
units = [(t, sp) for t in (1000, 3000) for sp in ('R0', 'R1', 'R2', 'R3', 'R4', 'R5')]
M = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi', 'n_unknown_cat')
def U(arm, m, seeds):
    return np.array([np.mean([o[arm][m] for o in R if (o['target'], o['split']) == u and o['seed'] in seeds]) for u in units])
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
def verdict(lo, hi): return '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
S3, S10 = range(3), range(10)
L = []
for tgt in (1000, 3000, 'all'):
    i = [k for k, u in enumerate(units) if tgt == 'all' or u[0] == tgt]
    L.append(f'== 2000 -> {tgt}')
    for arm, s in (('v1', S10), ('v2', S10), ('v1', S3), ('v2', S3), ('A-cat', S3)):
        L.append(f"  {arm:5s} seeds {len(s):2d}: " + '  '.join(f'{m} {U(arm, m, s)[i].mean():.3f}' for m in M))
L.append('== MAIN (register 5): acc_unknown_clu  A-cat - v2, seeds 0-2, 12 units')
d = U('A-cat', 'acc_unknown_clu', S3) - U('v2', 'acc_unknown_clu', S3); lo, hi = boot(d)
L.append(f'  {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict(lo, hi)}  per unit: ' + ' '.join(f'{x:+.2f}' for x in d))
L.append('== secondary / descriptive')
for a, b, m, s in (('A-cat', 'v2', 'nmi', S3), ('v2', 'v1', 'H', S10), ('v2', 'v1', 'acc_unknown_clu', S10)):
    d = U(a, m, s) - U(b, m, s); lo, hi = boot(d)
    L.append(f'  {m} {a} - {b} (seeds {len(s)}): {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict(lo, hi)}')
for tgt in (1000, 3000):
    i = [k for k, u in enumerate(units) if u[0] == tgt]
    d = (U('A-cat', 'acc_unknown_clu', S3) - U('v2', 'acc_unknown_clu', S3))[i]
    L.append(f'  {tgt}: A-cat - v2 acc_unknown_clu {d.mean():+.3f} (6 units, no interval)')
L.append('  per-split H v2 (seeds 0-9): ' + ' '.join(f'{u[0]}{u[1]} {x:.3f}' for u, x in zip(units, U('v2', 'H', S10))))
L.append('  per-split clu v2 / A-cat (seeds 0-2): ' + ' '.join(f'{u[0]}{u[1]} {x:.2f}/{y:.2f}' for u, x, y in zip(units, U('v2', 'acc_unknown_clu', S3), U('A-cat', 'acc_unknown_clu', S3))))
pl = np.array([np.mean([o['PLcat_own']['H'] for o in R if (o['target'], o['split']) == u and o['seed'] in S3]) for u in units])
L.append(f'  PLcat own decision H (descriptive, seeds 0-2): {pl.mean():.3f}')
open('/projects/sandbox/motor/summary_confirm.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
