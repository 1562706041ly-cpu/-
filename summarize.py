"""Summary of v40-cs runs (decisions_prerun.md items 25-30). Written after the run; computation only."""
import json
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
sys.path.insert(0, '/projects/sandbox/v34-cs')
import evaluate_cmp as EV  # noqa: E402

OUT = '/projects/sandbox/v40-cs'
ARMS = ('P1', 'P1cat', 'P2', 'P2cat')
MET = EV.METRICS
R = {(sp, s): json.load(open(f'{OUT}/runs/{sp}_s{s}.json')) for sp in EV.SPL for s in EV.SEEDS}
V1 = {k: json.load(open(f'/projects/sandbox/v34-cs/runs/{k[0]}_s{k[1]}.json'))['K10']['OT']['eval'] for k in R}
A = {a: {k: r[a]['eval'] for k, r in R.items()} for a in ARMS + ('V1REPRO',)}
A['v1'] = V1
L = []
P = lambda *x: L.append(' '.join(str(v) for v in x))
S = {}

# reproduction
exact = all(A['V1REPRO'][k][m] == V1[k][m] for k in R for m in V1[k])
S['v1repro_exact_all_keys'] = exact
P('V1REPRO (in-run) == v34-cs/runs K10.OT.eval on every key, 18 runs:', exact)

P('\n== 18-run means (T_eval) ==')
P('arm | ' + ' | '.join(MET) + ' | n_unknown_cat')
S['means'] = {}
for a in ('v1',) + ARMS:
    row = {m: float(np.mean([A[a][k][m] for k in R])) for m in MET}
    row['n_unknown_cat'] = float(np.mean([A[a][k]['n_unknown_cat'] for k in R]))
    row['sd_H_runs'] = float(np.std([A[a][k]['H'] for k in R], ddof=1))
    S['means'][a] = row
    P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) + f' | {row["n_unknown_cat"]:.2f}')

P('\n== per split (mean of 3 seeds) ==')
S['per_split'] = {}
for m in MET:
    P(f'-- {m}: split | ' + ' | '.join(('v1',) + ARMS))
    S['per_split'][m] = {}
    for sp in EV.SPL:
        vals = {a: float(np.mean([A[a][(sp, s)][m] for s in EV.SEEDS])) for a in ('v1',) + ARMS}
        S['per_split'][m][sp] = vals
        P(f'{sp} | ' + ' | '.join(f'{vals[a]:.3f}' for a in ('v1',) + ARMS))
P('-- H per run: split seed | ' + ' | '.join(('v1',) + ARMS))
for k in R:
    P(f'{k[0]} s{k[1]} | ' + ' | '.join(f'{A[a][k]["H"]:.3f}' for a in ('v1',) + ARMS))

P('\n== comparisons (split-level bootstrap 95 % CI, 6 splits, 10000, default_rng(0)) ==')
WORD = {'A better': '优于方法 v1', 'B better': '不如方法 v1', 'no difference': '未见差异'}
S['cmp'] = {}
pairs = [(a, 'v1') for a in ARMS] + [('P1cat', 'P1'), ('P2cat', 'P2')]
for a, b in pairs:
    for m in MET:
        c = EV.compare(A[a], A[b], m)
        S['cmp'][f'{a}-{b}|{m}'] = c
        if b == 'v1':
            w = WORD[c['verdict']] + ('' if m == 'H' else ' (次要/描述)')
        else:
            w = '描述'
        P(f'{a} - {b} {m}: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] >0/=0/<0 {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} '
          f'per-split {[round(x, 3) for x in c["per_split"]]} -> {w}')

P('\n== diagnostics (T_adapt labels; mean over 18 runs) ==')
DG = {a: [R[k][a]['diag'] for k in R] for a in ('V1REPRO',) + ARMS}
S['diag'] = {}
P('arm | purity K10 | AUROC e_j (n finite) | cos same-class | cos cross-class | cluster-decision acc | rho_s | n unknown-majority clusters')
for a, ds in DG.items():
    au = np.array([x['auroc_e'] for x in ds])
    row = dict(purity=float(np.mean([x['purity'] for x in ds])), purity_min=float(np.min([x['purity'] for x in ds])),
               auroc=float(np.nanmean(au)), auroc_n=int(np.isfinite(au).sum()), auroc_min=float(np.nanmin(au)),
               cos_same=float(np.mean([x['cos_same'] for x in ds])), cos_cross=float(np.mean([x['cos_cross'] for x in ds])),
               cdec=float(np.mean([x['cdec']['acc'] for x in ds])), rho=float(np.mean([x['rho_s'] for x in ds])),
               n_unk_major=float(np.mean([x['n_unknown_major_clusters'] for x in ds])))
    S['diag'][a] = row
    P(f'{a} | {row["purity"]:.3f} (min {row["purity_min"]:.3f}) | {row["auroc"]:.3f} ({row["auroc_n"]}, min {row["auroc_min"]:.3f}) | '
      f'{row["cos_same"]:.3f} | {row["cos_cross"]:.3f} | {row["cdec"]:.3f} | {row["rho"]:.4f} | {row["n_unk_major"]:.2f}')
P('-- per split purity / AUROC / cos_same (3-seed means)')
for sp in EV.SPL:
    P(sp + ' | ' + ' | '.join(
        f'{a}: {np.mean([R[(sp, s)][a]["diag"]["purity"] for s in EV.SEEDS]):.3f}/'
        f'{np.nanmean([R[(sp, s)][a]["diag"]["auroc_e"] for s in EV.SEEDS]):.3f}/'
        f'{np.mean([R[(sp, s)][a]["diag"]["cos_same"] for s in EV.SEEDS]):.3f}' for a in ('V1REPRO',) + ARMS))

P('\n== SSL loss (start = mean of first 10 steps, end = mean of last 50 steps) ==')
S['loss'] = {}
for a in ('P1', 'P2'):
    st = np.array([np.mean(R[k][f'{a}_loss'][:10]) for k in R])
    en = np.array([np.mean(R[k][f'{a}_loss'][-50:]) for k in R])
    mid = np.array([np.mean(R[k][f'{a}_loss'][len(R[k][f'{a}_loss']) // 2 - 25: len(R[k][f'{a}_loss']) // 2 + 25]) for k in R])
    S['loss'][a] = dict(start=float(st.mean()), start_rng=[float(st.min()), float(st.max())], mid=float(mid.mean()),
                        end=float(en.mean()), end_rng=[float(en.min()), float(en.max())], steps=len(R[(EV.SPL[0], 0)][f'{a}_loss']))
    P(f'{a}: steps {S["loss"][a]["steps"]}, start {st.mean():.3f} [{st.min():.3f}, {st.max():.3f}], middle {mid.mean():.3f}, '
      f'end {en.mean():.3f} [{en.min():.3f}, {en.max():.3f}]  (log(2N-1) = {np.log(2 * (256 if a == "P1" else 128) - 1):.3f})')

P('\n== runtime ==')
tt = {k: R[k]['t'] for k in R}
for key in ('P1_pretrain', 'P2_pretrain'):
    v = np.array([t[key] for t in tt.values()])
    P(f'{key}: mean {v.mean():.0f}s [{v.min():.0f}, {v.max():.0f}] (1 torch thread, 6 concurrent processes)')
S['runtime'] = {key: [float(t[key]) for t in tt.values()] for key in ('P1_pretrain', 'P2_pretrain')}
S['runtime']['job_total'] = [float(R[k]['t_total']) for k in R]
P(f'job total: mean {np.mean(S["runtime"]["job_total"]):.0f}s; wall = 3 batches x 6 processes (see logs_run_part*.txt)')

open(f'{OUT}/summary_v40_cs.txt', 'w').write('\n'.join(L) + '\n')
json.dump(S, open(f'{OUT}/summary_v40_cs.json', 'w'), indent=1)
print('\n'.join(L))
