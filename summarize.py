"""Summaries, reproduction checks and split-level paired bootstrap for v33-cs (decisions 14-18)."""
import json
import numpy as np

OUT = '/projects/sandbox/v33-cs'
V32 = '/projects/sandbox/v32-cs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
KS = (5, 10, 15)
MET = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']
ARMS = ['OO', 'MO', 'MOnotau', 'D_MO', 'D_OO']
R = {(sp, s): json.load(open(f'{OUT}/runs/{sp}_s{s}.json')) for sp in SPL for s in SEEDS}
R32 = {(sp, s): json.load(open(f'{V32}/runs/{sp}_s{s}.json')) for sp in SPL for s in SEEDS}
lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))
S = {}


def get(f, RR=R):
    return np.array([[f(RR[(sp, s)]) for s in SEEDS] for sp in SPL], float)


def boot(diff):
    m = diff.mean(1)
    g = np.random.default_rng(0)
    bs = m[g.integers(0, 6, (10000, 6))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    f = diff.ravel()
    return dict(mean=float(m.mean()), lo=float(lo), hi=float(hi), per_split=m.round(4).tolist(),
                n_pos=int((f > 1e-12).sum()), n_zero=int((abs(f) <= 1e-12).sum()), n_neg=int((f < -1e-12).sum()))


def word(b):
    if b['lo'] > 0:
        return '有提升'
    return '未见提升' + ('(区间整体 < 0)' if b['hi'] < 0 else '')


# ---------------------------------------------------------- reproduction (decision 14)
S['repro'] = {}
for mine, theirs in (('K5|OO', 'K5|M1chord'), ('K10|OO', 'Krule|M1chord'), ('K5|D_OO', 'K5|D_M0M1'),
                     ('K10|D_OO', 'Krule|D_M0M1')):
    a, b = mine.split('|'), theirs.split('|')
    err, nd = 0.0, 0
    for k in R:
        e = max(abs(R[k][a[0]][a[1]]['eval'][m] - R32[k][b[0]][b[1]]['eval'][m]) for m in MET)
        err = max(err, e)
        nd += e > 1e-9
    S['repro'][f'{mine} vs v32 {theirs}'] = dict(maxabs=err, n_runs_differ=nd)
    P(f'repro {mine} vs v32 {theirs}: max|diff| {err:.3g}, runs differing {nd}/18')
assert all(R32[k]['K_t'] == 10 for k in R32)
P('v32 K_t == 10 for all 18 runs: True')

# ---------------------------------------------------------- tau
P('\n== tau_s / tau per split (V-statistic; U-statistic diagnostic) ==')
S['tau'] = {}
for sp in SPL:
    r = R[(sp, 0)]
    assert all(abs(R[(sp, s)]['tau_s'] - r['tau_s']) < 1e-15 for s in SEEDS)
    tu = max(o['E_u'] for o in r['loio'])
    S['tau'][sp] = dict(tau_s=r['tau_s'], tau=r['tau'], tau_s_U=tu, loio=r['loio'])
    P(f'{sp}: tau_s {r["tau_s"]:.4f} tau {r["tau"]:.4f} | U-stat tau_s {tu:.4f} | LOIO E: ' +
      ', '.join(f'c{o["c"]}/{o["inst"]}(n{o["n_p"]}/{o["n_q"]})={o["E"]:.4f}' for o in r['loio']))

# ---------------------------------------------------------- e_j vs tau (diag)
P('\n== e_j distribution vs tau (seed 0), cluster majority label and size ==')
S['e_detail'] = {}
for K in KS:
    for sp in SPL:
        r = R[(sp, 0)]
        k = r[f'K{K}']
        rows = []
        for q in range(K):
            cnt = k['composition'][q]
            rows.append(dict(q=q, size=k['sizes'][q], maj=int(np.argmax(cnt)), cstar=k['cstar'][q], e=k['e'][q],
                             known=k['MO']['vmap'].get(str(q), None)))
        S['e_detail'][f'K{K}|{sp}'] = rows
        P(f'K{K} {sp} tau {r["tau"]:.4f}: ' + ' '.join(
            f'[{x["q"]}:n{x["size"]} maj{x["maj"]} c*{x["cstar"]} e{x["e"]:.3f}{"*" if x["known"] is not None else ""}]'
            for x in sorted(rows, key=lambda x: x['e'])))

# ---------------------------------------------------------- tables
S['tables'] = {}
for K in KS:
    kk = f'K{K}'
    P(f'\n== K={K}: mean over 18 runs ==')
    P('arm | ' + ' | '.join(MET) + ' | n_unk_cat | acc_u_m2o(diag) | n_claimed c0/c1 | claimed maj-correct c0/c1 | coverage c0/c1 | unk-clusters with known majority | H per split')
    pur = get(lambda r: r[kk]['purity'])
    S['tables'][kk] = dict(purity=float(pur.mean()), purity_split=pur.mean(1).round(3).tolist())
    for a in ARMS:
        row = {m: float(get(lambda r: r[kk][a]['eval'][m]).mean()) for m in MET}
        row['n_unknown_cat'] = float(get(lambda r: r[kk][a]['eval']['n_unknown_cat']).mean())
        row['n_unknown_cat_used_eval'] = float(get(lambda r: r[kk][a]['eval']['n_unknown_cat_used_eval']).mean())
        row['acc_u_m2o'] = float(get(lambda r: r[kk][a]['eval']['acc_unknown_clu_m2o_diag']).mean())
        for c in '01':
            row[f'n_claimed_{c}'] = float(get(lambda r: r[kk][a]['diag']['n_claimed'][c]).mean())
            row[f'maj_ok_{c}'] = float(get(lambda r: r[kk][a]['diag']['n_claimed_majority_correct'][c]).mean())
            row[f'cover_{c}'] = float(get(lambda r: r[kk][a]['diag']['known_coverage'][c]).mean())
        row['unk_majknown'] = float(get(lambda r: r[kk][a]['diag']['n_unknown_clusters_majority_known']).mean())
        row['H_split'] = get(lambda r: r[kk][a]['eval']['H']).mean(1).round(3).tolist()
        for m in MET[1:]:
            row[m + '_split'] = get(lambda r: r[kk][a]['eval'][m]).mean(1).round(3).tolist()
        S['tables'][kk][a] = row
        P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) +
          f' | {row["n_unknown_cat"]:.1f} | {row["acc_u_m2o"]:.3f} | {row["n_claimed_0"]:.2f}/{row["n_claimed_1"]:.2f}'
          f' | {row["maj_ok_0"]:.2f}/{row["maj_ok_1"]:.2f} | {row["cover_0"]:.3f}/{row["cover_1"]:.3f} | {row["unk_majknown"]:.2f} | {row["H_split"]}')
    P(f'purity {pur.mean():.3f} per split {pur.mean(1).round(3).tolist()}')
    fb = [(sp, s, f) for (sp, s), r in R.items() for f in r[kk]['MO_fallback']]
    S['tables'][kk]['MO_fallback'] = [dict(split=sp, seed=s, **f) for sp, s, f in fb]
    P(f'MO fallback (class had no cluster <= tau): {len(fb)} times in 18 runs; from-known reassignments '
      f'{sum(f["was_known"] for _, _, f in fb)}; by class ' +
      str({c: sum(f["c"] == c for _, _, f in fb) for c in (0, 1)}) + '; per split ' +
      str({sp: sum(x[0] == sp for x in fb) for sp in SPL}))
    nk = get(lambda r: sum(1 for q in range(K) if r[kk]['e'][q] <= r['tau']))
    S['tables'][kk]['n_clusters_below_tau'] = nk.mean(1).round(2).tolist()
    P(f'clusters with e_j <= tau per split (seed-mean): {nk.mean(1).round(2).tolist()}')

# ---------------------------------------------------------- claimed composition (seed 0, per split)
P('\n== claimed cluster composition (T_adapt true counts h,k1,u2,u3,u4 summed over claimed clusters; seed 0) ==')
S['composition'] = {}
for K in KS:
    for sp in SPL:
        r = R[(sp, 0)][f'K{K}']
        ent = {a: dict(n=r[a]['diag']['n_claimed'], comp=r[a]['diag']['claimed_composition']) for a in ('OO', 'MO', 'MOnotau', 'D_MO')}
        S['composition'][f'K{K}|{sp}'] = ent
        P(f'K{K} {sp}: ' + ' | '.join(f'{a}: c0 n{e["n"]["0"]} {[int(x) for x in e["comp"]["0"]]} c1 n{e["n"]["1"]} {[int(x) for x in e["comp"]["1"]]}'
                                        for a, e in ent.items()))
# all seeds summary of composition: fraction of claimed windows truly the claimed class
S['claimed_precision'] = {}
P('\n== claimed precision (true-class share of windows in clusters claimed by class c; pooled over 18 runs) ==')
for K in KS:
    for a in ('OO', 'MO', 'MOnotau', 'D_MO'):
        out = {}
        for c in '01':
            num = sum(R[k][f'K{K}'][a]['diag']['claimed_composition'][c][int(c)] for k in R)
            den = sum(sum(R[k][f'K{K}'][a]['diag']['claimed_composition'][c]) for k in R)
            out[c] = num / den if den else float('nan')
        S['claimed_precision'][f'K{K}|{a}'] = out
        P(f'K{K} {a}: c0 {out["0"]:.3f} c1 {out["1"]:.3f}')

# ---------------------------------------------------------- comparisons (decision 16-18)
comps = []
for K in KS:
    comps.append((f'MO − OO [K={K}]', ('MO', K), ('OO', K)))
comps.append(('MO(K=10) − M0(K=5, v3.2)', ('MO', 10), ('v32M0', 5)))
comps.append(('MO(K=10) − MO(K=5)', ('MO', 10), ('MO', 5)))
for K in KS:
    comps.append((f'MO − MO-noτ [K={K}]', ('MO', K), ('MOnotau', K)))


def val(arm, K, m):
    if arm == 'v32M0':
        return get(lambda r: r['K5']['M0']['eval'][m], R32)
    return get(lambda r: r[f'K{K}'][arm]['eval'][m])


P('\n== paired comparisons on H (split-level bootstrap 95% CI, 10000, rng 0); other metrics: mean diff only ==')
S['comparisons'] = []
for nm, a, b in comps:
    dif = val(*a, 'H') - val(*b, 'H')
    bb = boot(dif)
    bb.update(name=nm, verdict=word(bb))
    bb['other_mean_diff'] = {m: float((val(*a, m) - val(*b, m)).mean()) for m in MET[1:]}
    S['comparisons'].append(bb)
    P(f'{nm}: {bb["mean"]:+.4f} [{bb["lo"]:+.4f}, {bb["hi"]:+.4f}] runs +/0/- {bb["n_pos"]}/{bb["n_zero"]}/{bb["n_neg"]} '
      f'per split {bb["per_split"]} -> {bb["verdict"]} | other ' + ' '.join(f'{m} {v:+.3f}' for m, v in bb['other_mean_diff'].items()))
v32m0 = {m: float(val('v32M0', 5, m).mean()) for m in MET}
S['v32_M0_K5'] = v32m0
P('v3.2 M0 K5 means:', {m: round(v, 4) for m, v in v32m0.items()})

# ---------------------------------------------------------- unknown clustering & extra categories
P('\n== unknown clustering: Hungarian (registered) vs many-to-one diag, by number of unknown categories ==')
S['unk_cat'] = {}
for K in KS:
    for a in ('OO', 'MO', 'MOnotau', 'D_MO'):
        nc = get(lambda r: r[f'K{K}'][a]['eval']['n_unknown_cat'])
        au = get(lambda r: r[f'K{K}'][a]['eval']['acc_unknown_clu'])
        am = get(lambda r: r[f'K{K}'][a]['eval']['acc_unknown_clu_m2o_diag'])
        ru = get(lambda r: r[f'K{K}'][a]['eval']['rec_unknown'])
        S['unk_cat'][f'K{K}|{a}'] = dict(n_cat_mean=float(nc.mean()), n_cat_min=int(nc.min()), n_cat_max=int(nc.max()),
                                         acc_u=float(au.mean()), acc_u_m2o=float(am.mean()), gap=float((am - au).mean()),
                                         rec_u=float(ru.mean()), n_runs_gt3=int((nc > 3).sum()))
        P(f'K{K} {a}: unknown categories mean {nc.mean():.2f} (min {int(nc.min())}, max {int(nc.max())}, runs >3: {int((nc > 3).sum())}/18); '
          f'acc_u Hungarian {au.mean():.3f} vs m2o {am.mean():.3f} (gap {(am - au).mean():.3f}); rec_u {ru.mean():.3f}')

# ---------------------------------------------------------- U-statistic diagnostic: would MO decisions differ?
P('\n== U-statistic diagnostic (not used): clusters with e_j^U <= 1.5 tau_s^U vs registered V decision ==')
S['ustat'] = {}
for K in KS:
    nd, tot = 0, 0
    for k, r in R.items():
        tu = 1.5 * max(o['E_u'] for o in r['loio'])
        Eu = np.array(r[f'K{K}']['E_u'], float)
        for q in range(K):
            ku = np.nanmin(Eu[q]) <= tu
            kv = r[f'K{K}']['e'][q] <= r['tau']
            nd += ku != kv
            tot += 1
    S['ustat'][f'K{K}'] = dict(n_differ=nd, n_total=tot)
    P(f'K{K}: threshold decision differs in {nd}/{tot} clusters')

# ---------------------------------------------------------- runtime
t = np.array([R[k]['t_total'] for k in R])
tk = {K: float(np.mean([R[k][f'K{K}']['t'] for k in R])) for K in KS}
S['runtime'] = dict(per_job_mean=float(t.mean()), per_job_max=float(t.max()), per_K_mean=tk)
P('\nruntime per job mean %.2fs max %.2fs; per K mean' % (t.mean(), t.max()), {K: round(v, 3) for K, v in tk.items()})
json.dump(S, open(f'{OUT}/summary_v33_cs.json', 'w'), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, 'item') else str(o))
open(f'{OUT}/summary_v33_cs.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
