"""Evaluate the 144 GPU baseline runs (OVANet, DCC; signal input) on the 4 extra tasks and compare with v1/v2/v3
(seeds 0-2 paired, split-level bootstrap). Truth from data-cs-mt/splits (index files); data hashes from the run_info."""
import glob, json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools'); sys.path.insert(0, '/projects/sandbox/v33-cs')
import v33, evaluate_cmp as EV
X = '/projects/sandbox/.work/rcmt/x/runs_mt'
TASKS = ('50to100', '75to100', '50to75', '75to50'); SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
B = {}
for t in TASKS:
    for sp in SPL:
        s = np.load(f'splits/mt_{t}_{sp}.npz'); part = s['part_tgt']
        ye = s['y_tgt'][part == 1]; pool = s['meta_tgt']['pool_index'][part == 1]
        for b in ('OVANET', 'DCC'):
            for sd in (0, 1, 2):
                z = np.load(f'{X}/MT_{b}_{t}_{sp}_s{sd}/pred_cmp.npz')
                assert np.array_equal(z['pool_index_eval'], pool)
                B[(t, b, sp, sd)] = EV.evaluate_final(z['final'], ye, [0, 1], [2, 3, 4], int(z['n_unknown_cat']), str(z['clu_status']))
M = {(d['task'], d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('runs/*.json')) if d['task'] in TASKS}
L, out = [], {}
for t in TASKS:
    L.append(f'== {t} (seeds 0-2)')
    for n, get in (('v1', lambda sp, s: M[(t, sp, s)]['v1']), ('v2', lambda sp, s: M[(t, sp, s)]['v2']), ('v3', lambda sp, s: M[(t, sp, s)]['v3']),
                   ('OVANet', lambda sp, s: B[(t, 'OVANET', sp, s)]), ('DCC', lambda sp, s: B[(t, 'DCC', sp, s)])):
        ev = [get(sp, s) for sp in SPL for s in (0, 1, 2)]
        row = {k: float(np.nanmean([e[k] for e in ev])) for k in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')}
        out[f'{t}|{n}'] = row
        L.append(f"  {n:7s} acc_k {row['acc_known']:.3f} rec_u {row['rec_unknown']:.3f} H {row['H']:.3f} clu {row['acc_unknown_clu']:.3f}")
    for m in ('v1', 'v2', 'v3'):
        for b, bn in (('OVANET', 'OVANet'), ('DCC', 'DCC')):
            for k in ('H', 'acc_unknown_clu'):
                ps = [np.nanmean([M[(t, sp, s)][m][k] - B[(t, b, sp, s)][k] for s in (0, 1, 2)]) for sp in SPL]
                lo, hi = boot(ps); mu = float(np.mean(ps)); v = '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
                out[f'{t}|{m}-{bn}|{k}'] = (mu, lo, hi, v)
                L.append(f'    {m} - {bn} {k:16s} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}')
json.dump(out, open('summary_cmt.json', 'w'), ensure_ascii=False, indent=1)
open('summary_cmt.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
