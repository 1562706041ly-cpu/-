"""Direction C dev summary (register 3.3, 8.2). Unit = (task, split), mean over seeds 0-9; 36 units; bootstrap 10000 rng(0)."""
import json, glob, os, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('/projects/sandbox/ac-dev/runs_c/*.json'))]
assert len(R) == 1800
# reproducibility: open-scenario v1 / v2 equal the stored predictions of data-cs-mt (4 tasks x 6 splits x 10 seeds)
n_eq = n_chk = 0
for f in glob.glob('/projects/sandbox/ac-dev/runs_c/*_open.npz'):
    b = os.path.basename(f)[:-9]
    ref = f'/projects/sandbox/data-cs-mt/runs/{b}_preds.npz'
    if os.path.exists(ref):
        z, r = np.load(f), np.load(ref); n_chk += 1
        n_eq += np.array_equal(z['v2'], r['v2']) and np.array_equal(z['v1'], r['v1'])
TASKS = ('100to50', '100to75', '50to100', '75to100', '50to75', '75to50')
units = [(t, sp) for t in TASKS for sp in [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']]
def U(scen, arm, m):
    out = []
    for u in units:
        v = [o[arm][m] for o in R if o['scenario'] in scen and (o['task'], o['split']) == u]
        out.append(np.mean([float(x) for x in v]))
    return np.array(out)
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
L = [f'open-scenario v1/v2 identical to stored data-cs-mt predictions: {n_eq}/{n_chk}']
SC = {'open': ('open',), 'closed': ('closed',), 'single': ('u0', 'u1', 'u2')}
for name, sc in SC.items():
    L.append(f'== {name}')
    for a in ('v1', 'v1C', 'v2', 'v2C'):
        s = f"  {a:4s} false_reject {U(sc,a,'false_reject').mean():.3f}  says_no_unknown {U(sc,a,'says_no_unknown').mean():.3f}" \
            f"  n_unknown_cat {U(sc,a,'n_unknown_cat').mean():.2f}"
        if name != 'closed':
            s += f"  H {U(sc,a,'H').mean():.3f}  rec_u {U(sc,a,'rec_unknown').mean():.3f}  acc_k {U(sc,a,'acc_known').mean():.3f}  clu {U(sc,a,'acc_unknown_clu').mean():.3f}"
        L.append(s)
L.append('== registered rule (3.3)')
d1 = U(SC['closed'], 'v2C', 'false_reject') - U(SC['closed'], 'v2', 'false_reject'); lo1, hi1 = boot(d1)
d2 = U(SC['open'], 'v2C', 'H') - U(SC['open'], 'v2', 'H'); lo2, hi2 = boot(d2)
L.append(f'  rule 1 closed false_reject v2C - v2: {d1.mean():+.3f} [{lo1:+.3f}, {hi1:+.3f}] -> {"met" if hi1 < 0 else "NOT met"}')
L.append(f'  rule 2 open H v2C - v2: {d2.mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}] -> {"met" if lo2 > -0.02 else "NOT met"}')
L.append(f'  => C {"ADOPTED" if hi1 < 0 and lo2 > -0.02 else "NOT adopted"}')
L.append('== descriptive')
for name, sc, a, b, m in (('closed', SC['closed'], 'v1C', 'v1', 'false_reject'), ('open', SC['open'], 'v1C', 'v1', 'H'),
                          ('single', SC['single'], 'v2C', 'v2', 'H'), ('single', SC['single'], 'v1C', 'v1', 'H'),
                          ('open', SC['open'], 'v2C', 'v2', 'rec_unknown'), ('single', SC['single'], 'v2C', 'v2', 'rec_unknown')):
    d = U(sc, a, m) - U(sc, b, m); lo, hi = boot(d)
    L.append(f'  {name} {m} {a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
for t in TASKS:
    i = [k for k, u in enumerate(units) if u[0] == t]
    L.append(f"  {t}: closed false_reject v2 {U(SC['closed'],'v2','false_reject')[i].mean():.3f} v2C {U(SC['closed'],'v2C','false_reject')[i].mean():.3f};"
             f" open H v2 {U(SC['open'],'v2','H')[i].mean():.3f} v2C {U(SC['open'],'v2C','H')[i].mean():.3f}")
ab = [x['absorbed'] for o in R for x in o['v2C_log']]
L.append(f"  C test absorbed {np.mean(ab):.3f} of tested unknown clusters (v2C final rounds, all scenarios)")
for name, sc in SC.items():
    ab = [x['absorbed'] for o in R if o['scenario'] in sc for x in o['v2C_log']]
    L.append(f'    {name}: {np.mean(ab):.3f} of {len(ab)}')
open('/projects/sandbox/ac-dev/summary_c.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
