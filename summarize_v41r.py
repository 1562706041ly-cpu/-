"""Summary of v41r-cs (decisions_v41r.md item D). Written after the run; computation only."""
import json
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/cmp-cs-v1/sandbox_tools')
sys.path.insert(0, '/projects/sandbox/v41r-cs')
import evaluate_cmp as EV  # noqa: E402

OUT = '/projects/sandbox/v41r-cs'
OLD = '/projects/sandbox/v41-cs'
ARMS = ('PL-cat', 'PL-HN-cat', 'PL-z')
ALL = ('v1',) + ARMS
MET = EV.METRICS
NEW, OLDS = (3, 4, 5, 6, 7, 8, 9), (0, 1, 2)
SPL = EV.SPL
L = []
P = lambda *x: L.append(' '.join(str(v) for v in x))
S = {}
WORD = {'A better': '优于', 'B better': '不如', 'no difference': '未见差异'}


def load(d, seeds):
    return {(sp, s): json.load(open(f'{d}/runs/{sp}_s{s}.json')) for sp in SPL for s in seeds}


R = load(OUT, NEW)
RO = load(OLD, OLDS)
RA = {**RO, **R}
K_NEW = list(R)
K_ALL = [(sp, s) for sp in SPL for s in OLDS + NEW]


def arms(Rd):
    A = {a: {k: Rd[k][a]['final_eval'] for k in Rd} for a in ARMS}
    A['v1'] = {k: Rd[k]['round0']['eval'] for k in Rd}
    return A


A, AA = arms(R), arms(RA)
# checks
chk = all(all(R[k]['round0_check'].values()) for k in K_NEW)
v34eq = all(RO[k]['round0']['eval'][m] == json.load(open(f'/projects/sandbox/v34-cs/runs/{k[0]}_s{k[1]}.json'))['K10']['OT']['eval'][m]
            for k in RO for m in MET)
S['checks'] = dict(round0_eq_v40_all_new_runs=chk, old_round0_eq_frozen_v34=v34eq, n_new=len(K_NEW))
P('round0 == v40.method_v1 in all 42 new runs:', chk, '| v41-cs round0 == frozen v34:', v34eq)


def means_block(Ax, keys, tag):
    P(f'\n== {tag}: means over {len(keys)} runs (T_eval, final = round 3; v1 = round 0) ==')
    P('arm | ' + ' | '.join(MET) + ' | n_unknown_cat | sd_H(runs)')
    out = {}
    for a in ALL:
        row = {m: float(np.mean([Ax[a][k][m] for k in keys])) for m in MET}
        row['n_unknown_cat'] = float(np.mean([Ax[a][k]['n_unknown_cat'] for k in keys]))
        row['sd_H_runs'] = float(np.std([Ax[a][k]['H'] for k in keys], ddof=1))
        out[a] = row
        P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) + f' | {row["n_unknown_cat"]:.2f} | {row["sd_H_runs"]:.3f}')
    return out


def per_split_block(Ax, seeds, tag):
    P(f'\n== {tag}: per split (mean of {len(seeds)} seeds) ==')
    out = {}
    for m in MET + ('n_unknown_cat',):
        P(f'-- {m}: split | ' + ' | '.join(ALL))
        out[m] = {}
        for sp in SPL:
            vals = {a: float(np.mean([Ax[a][(sp, s)][m] for s in seeds])) for a in ALL}
            out[m][sp] = vals
            P(f'{sp} | ' + ' | '.join(f'{vals[a]:.3f}' for a in ALL))
    return out


def cmp_block(Ax, seeds, pairs, tag, verdict_pairs):
    EV.SEEDS = tuple(seeds)
    P(f'\n== {tag}: comparisons (per-split mean over {len(seeds)} seeds, 6 splits, bootstrap 10000, default_rng(0)) ==')
    out = {}
    for a, b in pairs:
        for m in MET:
            c = EV.compare(Ax[a], Ax[b], m)
            out[f'{a}-{b}|{m}'] = c
            w = WORD[c['verdict']] if ((a, b) in verdict_pairs and m == 'H') else '描述'
            P(f'{a} - {b} {m}: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] n={c["n_pairs"]} >0/=0/<0 '
              f'{c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]} per-split {[round(x, 3) for x in c["per_split"]]} -> {w}')
    return out


S['means_new'] = means_block(A, K_NEW, 'v4.1r seeds 3-9')
S['per_split_new'] = per_split_block(A, NEW, 'v4.1r seeds 3-9')
P('-- H per run: split seed | ' + ' | '.join(ALL))
for k in K_NEW:
    P(f'{k[0]} s{k[1]} | ' + ' | '.join(f'{A[a][k]["H"]:.3f}' for a in ALL))
PAIRS = [('PL-HN-cat', 'v1'), ('PL-cat', 'v1'), ('PL-HN-cat', 'PL-cat'), ('PL-z', 'v1'), ('PL-cat', 'PL-z')]
VERD = {('PL-HN-cat', 'v1'), ('PL-cat', 'v1'), ('PL-HN-cat', 'PL-cat')}
S['cmp_new'] = cmp_block(A, NEW, PAIRS, 'v4.1r seeds 3-9', VERD)

# pooled 10 seeds (descriptive only)
S['means_pooled'] = means_block(AA, K_ALL, 'POOLED seeds 0-9 (descriptive only)')
S['per_split_pooled'] = per_split_block(AA, OLDS + NEW, 'POOLED seeds 0-9 (descriptive only)')
S['cmp_pooled'] = cmp_block(AA, OLDS + NEW, PAIRS, 'POOLED seeds 0-9 (descriptive only, no verdict)', set())
EV.SEEDS = OLDS
S['cmp_old_check'] = {f'{a}-{b}': EV.compare(arms(RO)[a], arms(RO)[b], 'H') for a, b in PAIRS[:3]}
P('\nv41-cs seeds 0-2 recomputed (H): ' + '; '.join(f'{k} {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}]'
                                                  for k, c in S['cmp_old_check'].items()))


# per-round pseudo-label accuracy
def rounds(Rd, k, a):
    return [Rd[k]['round0']] + Rd[k][a]['rounds']


P('\n== per-round pseudo-label accuracy (all T_adapt), seeds 3-9, mean over 42 runs: r0 | r1 | r2 | r3 ==')
S['pl_rounds'] = {}
for a in ARMS:
    for q in ('acc_open', 'acc_hung', 'acc_known', 'rec_unknown'):
        seq = [float(np.mean([rounds(R, k, a)[t]['pl_all'][q] for k in K_NEW])) for t in range(4)]
        S['pl_rounds'][f'{a}|{q}'] = seq
        P(f'{a} {q}: ' + ' | '.join(f'{v:.3f}' for v in seq))
    seq = [float(np.mean([rounds(R, k, a)[t]['eval']['H'] for k in K_NEW])) for t in range(4)]
    S['pl_rounds'][f'{a}|T_eval_H'] = seq
    P(f'{a} T_eval H by round (diagnostic): ' + ' | '.join(f'{v:.3f}' for v in seq))
EV.SEEDS = NEW
P('-- r3 - r0 acc_open (descriptive, split bootstrap):')
S['pl_r3_r0'] = {}
for a in ARMS:
    for q in ('acc_open', 'acc_hung'):
        x3 = {k: {q: rounds(R, k, a)[3]['pl_all'][q]} for k in K_NEW}
        x0 = {k: {q: rounds(R, k, a)[0]['pl_all'][q]} for k in K_NEW}
        c = EV.compare(x3, x0, q)
        S['pl_r3_r0'][f'{a}|{q}'] = c
        P(f'{a} {q} r3-r0: {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] {c["n_gt"]}/{c["n_eq"]}/{c["n_lt"]}')

# identical pseudo-labels PL-cat vs PL-HN-cat
import v41  # noqa: E402  (agreement function only; same as in the run)
P('\n== PL-cat vs PL-HN-cat identity (seeds 3-9; 42 runs) ==')
S['identity'] = {}
for tag, Rd, keys, d in (('new', R, K_NEW, OUT), ('old', RO, list(RO), OLD)):
    row = {}
    for r in (1, 2, 3):
        ex, mt = 0, 0
        for k in keys:
            z = np.load(f'{d}/runs/{k[0]}_s{k[1]}_preds.npz')
            p, q = z[f'PL-cat_r{r}_pa'], z[f'PL-HN-cat_r{r}_pa']
            ex += int(np.array_equal(p, q))
            mt += int(v41.agreement(q, p)['matched'] == 1.0)
        row[f'r{r}'] = dict(exact=ex, matched=mt)
    ex, mt, agm = 0, 0, []
    for k in keys:
        z = np.load(f'{d}/runs/{k[0]}_s{k[1]}_preds.npz')
        p, q = z['PL-cat_r3_final'], z['PL-HN-cat_r3_final']
        ex += int(np.array_equal(p, q))
        g = v41.agreement(q, p)['matched']
        agm.append(g)
        mt += int(g == 1.0)
    row['teval_final'] = dict(exact=ex, matched=mt, mean_matched=float(np.mean(agm)))
    row['n'] = len(keys)
    S['identity'][tag] = row
    P(f'{tag} (n={len(keys)}): T_adapt pseudo-labels identical exact/matched r1 {row["r1"]["exact"]}/{row["r1"]["matched"]}, '
      f'r2 {row["r2"]["exact"]}/{row["r2"]["matched"]}, r3 {row["r3"]["exact"]}/{row["r3"]["matched"]}; final T_eval identical '
      f'exact/matched {ex}/{mt}, mean matched agreement {np.mean(agm):.3f}')
# per split final pseudo-label identity (new)
P('per split r3 identical (exact): ' + ', '.join(
    f'{sp} {sum(int(np.array_equal(np.load(f"{OUT}/runs/{sp}_s{s}_preds.npz")["PL-cat_r3_pa"], np.load(f"{OUT}/runs/{sp}_s{s}_preds.npz")["PL-HN-cat_r3_pa"])) for s in NEW)}/7'
    for sp in SPL))

# agreement with method v1 (final T_eval)
P('\n== final T_eval agreement with method v1 (seeds 3-9) open / matched ==')
S['agree_v1'] = {}
for a in ARMS:
    o = np.array([R[k][a]['rounds'][-1]['agree_v1_teval']['open'] for k in K_NEW])
    m = np.array([R[k][a]['rounds'][-1]['agree_v1_teval']['matched'] for k in K_NEW])
    per = {sp: float(np.mean([R[(sp, s)][a]['rounds'][-1]['agree_v1_teval']['matched'] for s in NEW])) for sp in SPL}
    byr = [float(np.mean([R[k][a]['rounds'][r]['agree_v1_teval']['matched'] for k in K_NEW])) for r in range(3)]
    S['agree_v1'][a] = dict(open=float(o.mean()), open_min=float(o.min()), matched=float(m.mean()), matched_min=float(m.min()),
                            n_identical=int((m == 1).sum()), per_split_matched=per, matched_by_round=byr)
    P(f'{a}: open {o.mean():.3f} (min {o.min():.3f}) matched {m.mean():.3f} (min {m.min():.3f}) n identical {(m == 1).sum()} '
      f'| by round r1/r2/r3 {[round(v, 3) for v in byr]} | ' + ', '.join(f'{sp} {v:.3f}' for sp, v in per.items()))

# loss / runtime brief
P('\n== loss (start first 10 / end last 50 steps), runtime ==')
for a in ARMS:
    P(a + ': ' + '; '.join(f'r{r + 1} {np.mean([np.mean(R[k][a]["loss"][r][:10]) for k in K_NEW]):.3f} -> '
                           f'{np.mean([np.mean(R[k][a]["loss"][r][-50:]) for k in K_NEW]):.3f}' for r in range(3)))
jt = np.array([R[k]['t_total'] for k in K_NEW])
S['runtime'] = dict(job_mean=float(jt.mean()), job_min=float(jt.min()), job_max=float(jt.max()))
P(f'job total mean {jt.mean():.1f}s [{jt.min():.1f}, {jt.max():.1f}]')

open(f'{OUT}/summary_v41r.txt', 'w').write('\n'.join(L) + '\n')
json.dump(S, open(f'{OUT}/summary_v41r.json', 'w'), indent=1, default=float)
print('\n'.join(L))
