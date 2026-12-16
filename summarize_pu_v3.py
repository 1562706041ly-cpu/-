"""Summarise pu-v3 (register_pu_v3.md sec. 3). Split-level bootstrap as in evaluate_cmp.compare, seeds 0-9."""
import glob, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/pu-v1')
import pu_data as PD

R = {(d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('/projects/sandbox/pu-v3/runs/*.json'))}
assert len(R) == 40
M = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi', 'n_unknown_cat')


def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cmp(a, b, k):
    ds = {sp: [R[(sp, s)][a][k] - R[(sp, s)][b][k] for s in range(10)] for sp in PD.SPL}
    ps = [float(np.mean(v)) for v in ds.values()]
    lo, hi = boot(ps); allv = np.concatenate(list(ds.values()))
    return dict(mean=float(np.mean(ps)), lo=lo, hi=hi, per_split=ps,
                verdict='A better' if lo > 0 else ('B better' if hi < 0 else 'no difference'),
                n_gt=int((allv > 1e-12).sum()), n_eq=int((abs(allv) <= 1e-12).sum()), n_lt=int((allv < -1e-12).sum()))


L, out = [], {}
L.append('means (40 runs)      ' + ' '.join(f'{k:>8s}' for k in M))
for m in ('v1', 'v2', 'v3'):
    out[m] = {k: float(np.mean([r[m][k] for r in R.values()])) for k in M}
    L.append(f'{m:20s} ' + ' '.join(f'{out[m][k]:8.3f}' for k in M))
L.append('per-split H')
for m in ('v1', 'v2', 'v3'):
    L.append(f'{m} ' + ' '.join(f"{sp}:{np.mean([R[(sp, s)][m]['H'] for s in range(10)]):.3f}" for sp in PD.SPL))
out['cmp'] = {}
for a, b, k in (('v3', 'v2', 'H'), ('v3', 'v2', 'acc_unknown_clu'), ('v3', 'v1', 'H')):
    c = cmp(a, b, k); out['cmp'][f'{a}-{b}|{k}'] = c
    L.append(f'{a} - {b} | {k:16s} {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] {c["verdict"]}  '
             f'(+{c["n_gt"]} ={c["n_eq"]} -{c["n_lt"]})  per split ' + ' '.join(f'{v:+.3f}' for v in c['per_split']))
cf = np.array([r['v3_rounds'][0]['changed_frac'] for r in R.values()])
ct = np.array([r['v3_rounds'][0]['changed_true_unknown'] for r in R.values()], float)
out['round1'] = dict(changed_frac=float(cf.mean()), runs_changed=int((cf > 0).sum()),
                     precision_mean_over_runs=float(np.nanmean(ct)))
L.append(f"round-1 correction: mean changed {cf.mean():.3f}, runs with change {(cf > 0).sum()}/40, "
         f"precision (mean over runs) {np.nanmean(ct):.3f}")
json.dump(out, open('/projects/sandbox/pu-v3/summary_pu_v3.json', 'w'), indent=1)
open('/projects/sandbox/pu-v3/summary_pu_v3.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
