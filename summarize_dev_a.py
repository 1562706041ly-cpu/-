import glob, json, sys
import numpy as np
sys.path.insert(0, '/projects/sandbox/mcc5')
import data_mcc5 as D
R = {(d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('/projects/sandbox/mcc5/dev_a/runs/*.json'))}
assert len(R) == 60
M = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi', 'n_unknown_cat')


def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cmp(a, b, k='H'):
    ps = [float(np.mean([R[(sp, s)][a][k] - R[(sp, s)][b][k] for s in range(10)])) for sp in D.SPL]
    lo, hi = boot(ps)
    return dict(mean=float(np.mean(ps)), lo=lo, hi=hi, per_split=ps)


L, out = [], {}
L.append('means (60 runs)       ' + ' '.join(f'{k:>9s}' for k in M))
for m in ('v1', 'v2', 'v3'):
    out[m] = {k: float(np.mean([r[m][k] for r in R.values()])) for k in M}
    L.append(f'{m:21s} ' + ' '.join(f'{out[m][k]:9.3f}' for k in M))
L.append('per-split H')
for m in ('v1', 'v2', 'v3'):
    L.append(f'{m} ' + ' '.join(f"{sp}:{np.mean([R[(sp, s)][m]['H'] for s in range(10)]):.3f}" for sp in D.SPL))
L.append('v1 diag: purity %.3f auroc_e %.3f' % (np.mean([r['v1_diag']['purity'] for r in R.values()]),
                                              np.nanmean([r['v1_diag']['auroc_e'] for r in R.values()])))
out['cmp'] = {}
for a, b in (('v2', 'v1'), ('v3', 'v2'), ('v3', 'v1')):
    c = cmp(a, b); out['cmp'][f'{a}-{b}'] = c
    L.append(f'{a} - {b} H {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] per split ' + ' '.join(f'{v:+.3f}' for v in c['per_split']))
S = {k: sum(r['mech'][k] for r in R.values()) for k in R[('M0', 0)]['mech']}
mech = dict(changed_frac=S['n_ch'] / S['n'], precision=S['ch_unk'] / max(1, S['n_ch']), base_rate=S['n_err'] / S['n_pk'],
            recall=S['ch_unk'] / max(1, S['n_err']), damage=S['ch_known'] / S['n_true_known_in_pk'],
            err_before=S['n_err'] / S['n'], err_after=(S['n_err'] - S['ch_unk'] + S['ch_known']) / S['n'])
out['mech'] = mech
out['mech_per_split'] = {}
for sp in D.SPL:
    T = {k: sum(R[(sp, s)]['mech'][k] for s in range(10)) for k in S}
    out['mech_per_split'][sp] = dict(precision=T['ch_unk'] / max(1, T['n_ch']), base_rate=T['n_err'] / T['n_pk'],
                                     changed_frac=T['n_ch'] / T['n'])
L.append('mechanism ' + json.dumps({k: round(v, 3) for k, v in mech.items()}))
for sp, v in out['mech_per_split'].items():
    L.append(f'  {sp} precision {v["precision"]:.3f} base {v["base_rate"]:.3f} changed {v["changed_frac"]:.3f}')
gate = mech['base_rate'] >= 0.10 and mech['precision'] > mech['base_rate']
out['premise_ok'] = gate
L.append(f'registered premise check (base >= 0.10 and precision > base): {gate}')
json.dump(out, open('/projects/sandbox/mcc5/dev_a/summary_dev_a.json', 'w'), indent=1)
open('/projects/sandbox/mcc5/dev_a/summary_dev_a.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
