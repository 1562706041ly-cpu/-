import glob, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/mcc5', '/projects/sandbox/cmp-cs-v1/sandbox_tools', '/projects/sandbox/v33-cs']
import data_mcc5 as D, v33, evaluate_cmp as EV
SPL = D.SPL
R = {(d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('/projects/sandbox/mcc5/confirm/runs/*.json'))}
assert len(R) == 60
nopen = len(np.load(D.OPEN)['meta'])
B = {}
for sp in SPL:
    b = D.build(sp, 1000); ti = b['ti'] - nopen; part = b['part']
    ye = b['yt'][part == 1]; pool = ti[part == 1]
    for m in ('OVANET', 'DCC', 'PLACLM'):
        for s in (0, 1, 2):
            z = np.load(f'/projects/sandbox/.work/rmc5/x/runs_mc5/MC5_{m}_{sp}_s{s}/pred_cmp.npz')
            assert np.array_equal(np.asarray(z['pool_index_eval']), pool), (m, sp)
            B[(m, sp, s)] = EV.evaluate_final(z['final'], ye, [0, 1], [2, 3, 4], int(z['n_unknown_cat']), str(z['clu_status']))
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0); mm = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))
def V(lo, hi): return '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
def cmp(fa, fb, seeds):
    ps = [np.nanmean([fa(sp, s) - fb(sp, s) for s in seeds]) for sp in SPL]; ps = [p for p in ps if np.isfinite(p)]
    lo, hi = boot(ps); return dict(mean=float(np.mean(ps)), lo=lo, hi=hi, verdict=V(lo, hi), per_split=[float(p) for p in ps], n_splits=len(ps))
MET = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi', 'n_unknown_cat')
out, L = {'means_0_9': {}, 'means_0_2': {}, 'cmp': {}}, []
L.append('means seeds 0-9: ' )
for m in ('v1', 'v2', 'v3', 'v3W'):
    out['means_0_9'][m] = {k: float(np.nanmean([R[x][m][k] for x in R])) for k in MET}
    L.append(f"  {m:5s} " + ' '.join(f"{k} {out['means_0_9'][m][k]:.3f}" for k in MET))
L.append('per-split H (seeds 0-9): ' + ' | '.join(f"{m}: " + ' '.join(f"{np.mean([R[(sp, s)][m]['H'] for s in range(10)]):.3f}" for sp in SPL) for m in ('v2', 'v3', 'v3W')))
for a, b in (('v3W', 'v2'), ('v3', 'v2'), ('v3W', 'v3'), ('v2', 'v1')):
    c = cmp(lambda sp, s: R[(sp, s)][a]['H'], lambda sp, s: R[(sp, s)][b]['H'], range(10)); out['cmp'][f'{a}-{b}|H'] = c
    L.append(f"{'主判定 ' if a == 'v3W' and b == 'v2' else ''}{a} - {b} H: {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] {c['verdict']}  per split " + ' '.join(f'{v:+.3f}' for v in c['per_split']))
L.append('means seeds 0-2:')
for m in ('v1', 'v2', 'v3', 'v3W'):
    out['means_0_2'][m] = {k: float(np.nanmean([R[(sp, s)][m][k] for sp in SPL for s in (0, 1, 2)])) for k in MET}
for b in ('OVANET', 'DCC', 'PLACLM'):
    out['means_0_2'][b] = {k: float(np.nanmean([B[(b, sp, s)][k] for sp in SPL for s in (0, 1, 2)])) for k in MET}
for m, v in out['means_0_2'].items():
    L.append(f"  {m:7s} " + ' '.join(f"{k} {v[k]:.3f}" for k in MET))
for m in ('v1', 'v2', 'v3', 'v3W'):
    for b in ('OVANET', 'DCC', 'PLACLM'):
        for k in ('H', 'acc_unknown_clu'):
            c = cmp(lambda sp, s: R[(sp, s)][m][k], lambda sp, s: B[(b, sp, s)][k], (0, 1, 2)); out['cmp'][f'{m}-{b}|{k}'] = c
            L.append(f"  {m} - {b} {k:16s} {c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] {c['verdict']} (splits {c['n_splits']})")
# mechanism
for name, key in (('v3', 'v3_rounds'), ('v3W', 'v3W_rounds')):
    r1 = [R[x][key][0] for x in R]
    nch = sum(r.get('n_changed', 0) for r in r1) if 'n_changed' in r1[0] else None
    if nch is not None:
        ntu = sum(r['n_changed_true_unknown'] for r in r1); L.append(f'{name} round-1: changed {nch}, precision {ntu / max(1, nch):.3f}, whole-cluster {sum(r.get("n_whole", 0) for r in r1)}')
S = {k: sum(R[x]['mech_v3'][k] for x in R) for k in R[('M0', 0)]['mech_v3']}
L.append(f"v3 mechanism: base rate {S['n_err'] / S['n_pk']:.3f}, precision {S['ch_unk'] / max(1, S['n_ch']):.3f}, recall {S['ch_unk'] / max(1, S['n_err']):.3f}, damage {S['ch_known'] / S['n_true_known_in_pk']:.3f}")
json.dump(out, open('/projects/sandbox/mcc5/confirm/summary_confirm.json', 'w'), ensure_ascii=False, indent=1)
open('/projects/sandbox/mcc5/confirm/summary_confirm.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
