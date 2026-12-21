"""Direction A dev summary (register 2.4). Unit = (task, split), mean over seeds 0-2; 12 units; bootstrap 10000, rng(0)."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('/projects/sandbox/ac-dev/runs_a/*.json'))]
assert len(R) == 36
ok = 0
for o in R:
    t = {'100to50': '50', '100to75': '75'}[o['task']]
    c = json.load(open(f"/projects/sandbox/cnn-enc/runs/{t}_{o['split']}_s{o['seed']}.json"))
    ok += all(o['PLz_own'][m] == c['PLz'][m] for m in c['PLz']) and all(o['PLcat_own'][m] == c['PLcat'][m] for m in c['PLcat'])
print(f'CNN reproduces cnn-enc exactly: {ok}/36')
ARMS = ('v2', 'A-hand', 'A-z', 'A-cat')
units = sorted(set((o['task'], o['split']) for o in R))
def unit(arm, m):
    return np.array([np.mean([o[arm][m] for o in R if (o['task'], o['split']) == u]) for u in units])
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
lines = []
for task in ('100to50', '100to75', 'all'):
    sel = [i for i, u in enumerate(units) if task == 'all' or u[0] == task]
    lines.append(f'== {task}')
    for a in ARMS:
        lines.append(f"  {a:7s} H {unit(a,'H')[sel].mean():.3f}  acc_unknown_clu {unit(a,'acc_unknown_clu')[sel].mean():.3f}"
                     f"  nmi {unit(a,'nmi')[sel].mean():.3f}  n_unknown_cat {unit(a,'n_unknown_cat')[sel].mean():.2f}")
lines.append('== comparisons, acc_unknown_clu, 12 units')
for a, b in (('A-hand', 'v2'), ('A-z', 'v2'), ('A-cat', 'v2'), ('A-z', 'A-hand'), ('A-cat', 'A-hand'), ('A-cat', 'A-z')):
    d = unit(a, 'acc_unknown_clu') - unit(b, 'acc_unknown_clu'); lo, hi = boot(d)
    v = '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
    lines.append(f'  {a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {v}')
# selection rule
means = {a: unit(a, 'acc_unknown_clu').mean() for a in ARMS[1:]}
lb = {a: boot(unit(a, 'acc_unknown_clu') - unit('v2', 'acc_unknown_clu'))[0] for a in ARMS[1:]}
lbh = {a: boot(unit(a, 'acc_unknown_clu') - unit('A-hand', 'acc_unknown_clu'))[0] for a in ('A-z', 'A-cat')}
if all(lbh[a] <= 0 for a in lbh):
    pick = 'A-hand' if lb['A-hand'] > 0 else None
    why = 'CNN arms not better than A-hand'
else:
    cand = [a for a in ARMS[1:] if lb[a] > 0]
    pick = max(cand, key=lambda a: means[a]) if cand else None
    why = 'highest mean with lower bound vs v2 > 0'
lines.append(f'== selection (register 2.4): {pick}  ({why}); lower bounds vs v2 {lb}; vs A-hand {lbh}')
open('/projects/sandbox/ac-dev/summary_a.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
