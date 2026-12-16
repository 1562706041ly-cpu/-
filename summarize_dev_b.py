import glob, json, sys
import numpy as np
sys.path.insert(0, '/projects/sandbox/mcc5')
import data_mcc5 as D
A = {(d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('/projects/sandbox/mcc5/dev_a/runs/*.json'))}
B = {(d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('/projects/sandbox/mcc5/dev_b/runs/*.json'))}
assert len(A) == len(B) == 60
ARMS = ('K', 'G', 'W', 'KG')


def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def get(k, arm):
    return B[k][arm]['final_eval'] if arm in ARMS else A[k][arm]


L, out = [], {}
for arm in ('v2', 'v3') + ARMS:
    ev = [get(k, arm) for k in A]
    row = {m: float(np.mean([e[m] for e in ev])) for m in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')}
    if arm in ARMS:
        r1 = [B[k][arm]['rounds'][0] for k in A]
        nch = sum(r['n_changed'] for r in r1); ntu = sum(r['n_changed_true_unknown'] for r in r1)
        row['r1_precision'] = ntu / nch if nch else float('nan')
        row['r1_changed'] = nch
        row['n_whole'] = sum(r.get('n_whole', 0) for r in r1)
        ps = [float(np.mean([get((sp, s), arm)['H'] - A[(sp, s)]['v3']['H'] for s in range(10)])) for sp in D.SPL]
        lo, hi = boot(ps)
        row.update(dH_v3=float(np.mean(ps)), lo=lo, hi=hi, per_split=ps,
                   d_acck=row['acc_known'] - float(np.mean([A[k]['v3']['acc_known'] for k in A])))
        row['eligible'] = bool(row['dH_v3'] > 0 and lo > -0.01 and row['r1_precision'] >= 0.9 and row['d_acck'] >= -0.02)
        ps2 = [float(np.mean([get((sp, s), arm)['H'] - A[(sp, s)]['v2']['H'] for s in range(10)])) for sp in D.SPL]
        row['dH_v2'] = float(np.mean(ps2)); row['lo_v2'], row['hi_v2'] = boot(ps2)
    out[arm] = row
    s = f"{arm:3s} acc_k {row['acc_known']:.3f} rec_u {row['rec_unknown']:.3f} H {row['H']:.3f} clu {row['acc_unknown_clu']:.3f}"
    if arm in ARMS:
        s += (f" | -v3 {row['dH_v3']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}] d_acck {row['d_acck']:+.3f} "
              f"r1 prec {row['r1_precision']:.3f} (n {row['r1_changed']}) whole {row['n_whole']} eligible {row['eligible']} "
              f"| -v2 {row['dH_v2']:+.3f} [{row['lo_v2']:+.3f}, {row['hi_v2']:+.3f}] per split "
              + ' '.join(f'{v:+.3f}' for v in row['per_split']))
    L.append(s)
el = [a for a in ARMS if out[a]['eligible']]
choice = max(el, key=lambda a: out[a]['H']) if el else 'v3 (original)'
out['choice'] = choice
L.append(f'eligible: {el}; frozen as optimised v3: {choice}')
json.dump(out, open('/projects/sandbox/mcc5/dev_b/summary_dev_b.json', 'w'), indent=1)
open('/projects/sandbox/mcc5/dev_b/summary_dev_b.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
