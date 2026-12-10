"""Summary of v41-cs runs (decisions_prerun.md items 24-37). Written after the run; computation only."""
import json
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
sys.path.insert(0, '/projects/sandbox/v34-cs')
import evaluate_cmp as EV  # noqa: E402

OUT = '/projects/sandbox/v41-cs'
ARMS = ('PL-cat', 'PL-HN-cat', 'PL-z')
MET = EV.METRICS
KEYS = [(sp, s) for sp in EV.SPL for s in EV.SEEDS]
R = {k: json.load(open(f'{OUT}/runs/{k[0]}_s{k[1]}.json')) for k in KEYS}
V1 = {k: json.load(open(f'/projects/sandbox/v34-cs/runs/{k[0]}_s{k[1]}.json'))['K10']['OT']['eval'] for k in KEYS}
A = {a: {k: R[k][a]['final_eval'] for k in KEYS} for a in ARMS}
A['v1'] = V1
L = []
P = lambda *x: L.append(' '.join(str(v) for v in x))
S = {}
WORD = {'A better': '优于方法 v1', 'B better': '不如方法 v1', 'no difference': '未见差异'}

# round-0 checks
r0_exact = all(R[k]['round0']['eval'][m] == V1[k][m] for k in KEYS for m in V1[k])
r0_chk = all(all(R[k]['round0_check'].values()) for k in KEYS)
c0 = json.load(open(f'{OUT}/check_round0.json'))
S['round0'] = dict(eval_equal_frozen=r0_exact, eq_v40_in_run=r0_chk, check_round0_all_exact=c0['all_exact'])
P('round 0 (teacher) == frozen v34 K10.OT.eval on every key:', r0_exact, '| == v40.method_v1 in run:', r0_chk,
  '| check_round0 (T_adapt pseudo-labels per window, composition, vmap, group, e, T_eval preds):', c0['all_exact'])

P('\n== 18-run means (T_eval, final = round 3) ==')
P('arm | ' + ' | '.join(MET) + ' | n_unknown_cat | sd_H(runs)')
S['means'] = {}
for a in ('v1',) + ARMS:
    row = {m: float(np.mean([A[a][k][m] for k in KEYS])) for m in MET}
    row['n_unknown_cat'] = float(np.mean([A[a][k]['n_unknown_cat'] for k in KEYS]))
    row['sd_H_runs'] = float(np.std([A[a][k]['H'] for k in KEYS], ddof=1))
    S['means'][a] = row
    P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) + f' | {row["n_unknown_cat"]:.2f} | {row["sd_H_runs"]:.3f}')

P('\n== per split (mean of 3 seeds) ==')
S['per_split'] = {}
for m in MET + ('n_unknown_cat',):
    P(f'-- {m}: split | ' + ' | '.join(('v1',) + ARMS))
    S['per_split'][m] = {}
    for sp in EV.SPL:
        vals = {a: float(np.mean([A[a][(sp, s)][m] for s in EV.SEEDS])) for a in ('v1',) + ARMS}
        S['per_split'][m][sp] = vals
        P(f'{sp} | ' + ' | '.join(f'{vals[a]:.3f}' for a in ('v1',) + ARMS))
P('-- H per run: split seed | ' + ' | '.join(('v1',) + ARMS))
for k in KEYS:
    P(f'{k[0]} s{k[1]} | ' + ' | '.join(f'{A[a][k]["H"]:.3f}' for a in ('v1',) + ARMS))

P('\n== comparisons (split-level bootstrap 95 % CI, 6 splits, 10000, default_rng(0)) ==')
S['cmp'] = {}
for a, b in [(a, 'v1') for a in ARMS] + [('PL-HN-cat', 'PL-cat'), ('PL-cat', 'PL-z')]:
    for m in MET:
        c = EV.compare(A[a], A[b], m)
        S['cmp'][f'{a}-{b}|{m}'] = c
        w = (WORD[c['verdict']] + ('' if m == 'H' else ' (次要/描述)')) if b == 'v1' else '描述'
        P(f'{a} - {b} {m}: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] >0/=0/<0 {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} '
          f'per-split {[round(x, 3) for x in c["per_split"]]} -> {w}')


# per-round diagnostics
def rounds(k, a):
    return [R[k]['round0']] + R[k][a]['rounds']


def get(rec, path):
    x = rec
    for p in path.split('.'):
        x = x[p]
    return x


DIAG = [('pl_all.acc_open', 'PL acc open (all)'), ('pl_all.acc_hung', 'PL acc hung (all)'),
        ('pl_all.acc_known', 'PL acc known part'), ('pl_all.rec_unknown', 'PL unknown recall'),
        ('pl_sel.acc_open', 'PL acc open (selected)'), ('pl_sel.acc_hung', 'PL acc hung (selected)'),
        ('pl_sel.frac_true_unknown', 'selected: frac true unknown'), ('pl_all.frac_true_unknown', 'all: frac true unknown'),
        ('agree_prev.open', 'agree prev (open)'), ('agree_prev.matched', 'agree prev (matched)'),
        ('diag.purity', 'purity K10'), ('diag.auroc_e', 'AUROC e_j'), ('diag.cdec.acc', 'cluster decision acc'),
        ('diag.n_unknown_cat', 'n unknown cat (adapt)'), ('eval.H', 'T_eval H'),
        ('agree_v1_teval.open', 'agree v1 T_eval (open)'), ('agree_v1_teval.matched', 'agree v1 T_eval (matched)')]
P('\n== per-round diagnostics (T_adapt labels; mean over 18 runs; round 0 = teacher = method v1) ==')
S['rounds'] = {}
for a in ARMS:
    P(f'-- {a}: quantity | r0 | r1 | r2 | r3')
    S['rounds'][a] = {}
    for path, name in DIAG:
        row = []
        for t in range(4):
            vals = []
            for k in KEYS:
                rec = rounds(k, a)[t]
                if t == 0 and path.startswith('agree_prev'):
                    continue
                if t == 0 and path.startswith('agree_v1_teval'):
                    vals.append(1.0)
                    continue
                vals.append(get(rec, path))
            v = np.array(vals, float)
            row.append((float(np.nanmean(v)), int(np.isfinite(v).sum())) if len(v) else (float('nan'), 0))
        S['rounds'][a][path] = row
        P(f'{name} | ' + ' | '.join(('—' if n == 0 else f'{m:.3f}' + ('' if n == 18 else f' (n={n})')) for m, n in row))

P('\n== does pseudo-label accuracy rise? (round 3 - round 0, split-level bootstrap; acc_open primary) ==')
S['rise'] = {}
RW = {'A better': '上升', 'B better': '下降', 'no difference': '未见变化'}
for a in ARMS:
    for q in ('acc_open', 'acc_hung'):
        x3 = {k: {q: rounds(k, a)[3]['pl_all'][q]} for k in KEYS}
        x0 = {k: {q: rounds(k, a)[0]['pl_all'][q]} for k in KEYS}
        c = EV.compare(x3, x0, q)
        seq = [S['rounds'][a][f'pl_all.{q}'][t][0] for t in range(4)]
        mono = 'increasing' if all(seq[i + 1] > seq[i] for i in range(3)) else (
            'decreasing' if all(seq[i + 1] < seq[i] for i in range(3)) else 'not monotone')
        c['seq'] = seq
        c['monotone'] = mono
        S['rise'][f'{a}|{q}'] = c
        tag = RW[c['verdict']] + ('' if q == 'acc_open' else ' (描述)')
        P(f'{a} {q}: r3 - r0 {c["mean"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}] >0/=0/<0 {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} '
          f'per-split {[round(v, 4) for v in c["per_split"]]} seq {[round(v, 4) for v in seq]} ({mono}) -> {tag}')
    # also r1 - r0 descriptive
    x1 = {k: {'acc_open': rounds(k, a)[1]['pl_all']['acc_open']} for k in KEYS}
    x0 = {k: {'acc_open': rounds(k, a)[0]['pl_all']['acc_open']} for k in KEYS}
    c = EV.compare(x1, x0, 'acc_open')
    S['rise'][f'{a}|acc_open_r1-r0'] = c
    P(f'{a} acc_open r1 - r0 (描述): {c["mean"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}]')

P('\n== delivery rule (decisions 34) ==')
S['delivery'] = {}
for a in ARMS:
    better = S['cmp'][f'{a}-v1|H']['verdict'] == 'A better'
    rise = S['rise'][f'{a}|acc_open']['verdict'] == 'A better'
    S['delivery'][a] = dict(H_better=better, pl_rise=rise, deliver=better and rise)
    P(f'{a}: H better than v1: {better}; pseudo-label accuracy rises: {rise} -> deliver: {better and rise}')

P('\n== final T_eval agreement with method v1 (round 3 vs round 0), per split (3-seed means) open / matched ==')
S['agree_v1_final'] = {}
for a in ARMS:
    per = {sp: [np.mean([R[(sp, s)][a]['rounds'][-1]['agree_v1_teval'][x] for s in EV.SEEDS]) for x in ('open', 'matched')]
           for sp in EV.SPL}
    allv = [[R[k][a]['rounds'][-1]['agree_v1_teval'][x] for k in KEYS] for x in ('open', 'matched')]
    S['agree_v1_final'][a] = dict(per_split=per, mean_open=float(np.mean(allv[0])), mean_matched=float(np.mean(allv[1])),
                                  min_open=float(np.min(allv[0])), min_matched=float(np.min(allv[1])))
    P(f'{a}: mean open {np.mean(allv[0]):.3f} (min {np.min(allv[0]):.3f}), matched {np.mean(allv[1]):.3f} '
      f'(min {np.min(allv[1]):.3f}) | ' + ' | '.join(f'{sp} {v[0]:.3f}/{v[1]:.3f}' for sp, v in per.items()))

P('\n== per-split pseudo-label acc_open r0 -> r3 (3-seed means) ==')
for sp in EV.SPL:
    P(sp + ' | ' + ' | '.join(
        f'{a}: ' + '/'.join(f'{np.mean([rounds((sp, s), a)[t]["pl_all"]["acc_open"] for s in EV.SEEDS]):.3f}' for t in range(4))
        for a in ARMS))

P('\n== SupCon loss (per round: start = mean of first 10 steps, end = mean of last 50 steps) ==')
S['loss'] = {}
for a in ARMS:
    S['loss'][a] = []
    for r in range(3):
        st = np.array([np.mean(R[k][a]['loss'][r][:10]) for k in KEYS])
        en = np.array([np.mean(R[k][a]['loss'][r][-50:]) for k in KEYS])
        S['loss'][a].append(dict(start=float(st.mean()), start_rng=[float(st.min()), float(st.max())],
                                 end=float(en.mean()), end_rng=[float(en.min()), float(en.max())]))
        P(f'{a} round {r + 1}: start {st.mean():.3f} [{st.min():.3f}, {st.max():.3f}] end {en.mean():.3f} [{en.min():.3f}, {en.max():.3f}]')

P('\n== runtime (1 torch thread, 6 concurrent processes) ==')
S['runtime'] = {}
for a in ARMS:
    tr = np.array([sum(R[k]['t'][f'{a}_train_r{r}'] for r in (1, 2, 3)) for k in KEYS])
    de = np.array([sum(R[k]['t'][f'{a}_decision_r{r}'] for r in (1, 2, 3)) for k in KEYS])
    S['runtime'][a] = dict(train=float(tr.mean()), decision=float(de.mean()))
    P(f'{a}: training 3x1000 steps mean {tr.mean():.1f}s [{tr.min():.1f}, {tr.max():.1f}]; 3 decisions {de.mean():.1f}s')
jt = np.array([R[k]['t_total'] for k in KEYS])
S['runtime']['job_total'] = jt.tolist()
P(f'job total mean {jt.mean():.1f}s [{jt.min():.1f}, {jt.max():.1f}]; wall = 3 slices x 6 processes (logs_run_part*.txt)')

open(f'{OUT}/summary_v41_cs.txt', 'w').write('\n'.join(L) + '\n')
json.dump(S, open(f'{OUT}/summary_v41_cs.json', 'w'), indent=1, default=float)
print('\n'.join(L))
