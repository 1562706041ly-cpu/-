"""Summaries, reproduction checks and split-level paired bootstrap for v34-cs (decisions 2, 14-19)."""
import json
import numpy as np

OUT = '/projects/sandbox/v34-cs'
V33 = '/projects/sandbox/v33-cs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
KS = (5, 10, 15)
MET = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']
ARMS = ['OT', 'OTnoMin', 'OTnoMerge', 'MOnotau', 'OO']
R = {(sp, s): json.load(open(f'{OUT}/runs/{sp}_s{s}.json')) for sp in SPL for s in SEEDS}
R33 = {(sp, s): json.load(open(f'{V33}/runs/{sp}_s{s}.json')) for sp in SPL for s in SEEDS}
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
        return '提升'
    if b['n_zero'] == 18:
        return '未见提升(两者完全相同)'
    return '未见提升' + ('(区间整体 < 0)' if b['hi'] < 0 else '')


# ---------------------------------------------------------- reproduction vs v33 (decision 2)
S['repro'] = {}
for K in KS:
    kk = f'K{K}'
    e_err = max(float(np.max(np.abs(np.array(R[k][kk]['E']) - np.array(R33[k][kk]['E'])))) for k in R)
    for a in ('OO', 'MOnotau'):
        err, nd, nv = 0.0, 0, 0
        for k in R:
            ev, ev3 = R[k][kk][a]['eval'], R33[k][kk][a]['eval']
            e = max(abs(ev[m] - ev3[m]) for m in MET + ['n_unknown_cat', 'acc_unknown_clu_m2o_diag'])
            err = max(err, e)
            nd += e > 1e-9
            nv += R[k][kk][a]['vmap'] != R33[k][kk][a]['vmap']
        S['repro'][f'{kk}|{a}'] = dict(maxabs=err, n_runs_differ=nd, n_vmap_differ=nv, E_maxabs=e_err)
        P(f'repro {kk} {a} vs v33: max|diff| {err:.3g}, runs differing {nd}/18, vmap differing {nv}/18, E max|diff| {e_err:.3g}')

# ---------------------------------------------------------- rho_s
P('\n== rho_s per split x seed (max over known classes of k-means(2) half-half V-statistic energy) ==')
S['rho'] = {}
for sp in SPL:
    vals = [R[(sp, s)]['rho_s'] for s in SEEDS]
    det = [[(o['c'], o['n0'], o['n1'], round(o['E'], 4)) for o in R[(sp, s)]['rho_detail']] for s in SEEDS]
    S['rho'][sp] = dict(rho=vals, detail=det)
    P(f'{sp}: rho_s {[round(v, 4) for v in vals]} | (class, n0, n1, E) {det}')

# ---------------------------------------------------------- tables
S['tables'] = {}
for K in KS:
    kk = f'K{K}'
    P(f'\n== K={K}: mean over 18 runs ==')
    P('arm | ' + ' | '.join(MET) + ' | n_unk_cat (min-max) | acc_u_m2o(diag) | cluster-decision acc (w) | known->unk / unk->known clusters | H per split')
    S['tables'][kk] = {}
    for a in ARMS:
        row = {m: float(get(lambda r: r[kk][a]['eval'][m]).mean()) for m in MET}
        nc = get(lambda r: r[kk][a]['eval']['n_unknown_cat'])
        row.update(n_unknown_cat=float(nc.mean()), n_unknown_cat_min=int(nc.min()), n_unknown_cat_max=int(nc.max()),
                   n_unknown_cat_split=nc.mean(1).round(2).tolist(),
                   acc_u_m2o=float(get(lambda r: r[kk][a]['eval']['acc_unknown_clu_m2o_diag']).mean()),
                   cdec=float(get(lambda r: r[kk][a]['cdec']['acc']).mean()),
                   cdec_w=float(get(lambda r: r[kk][a]['cdec']['acc_w']).mean()),
                   k2u=float(get(lambda r: r[kk][a]['cdec']['n_known_as_unknown']).mean()),
                   u2k=float(get(lambda r: r[kk][a]['cdec']['n_unknown_as_known']).mean()))
        for m in MET:
            row[m + '_split'] = get(lambda r: r[kk][a]['eval'][m]).mean(1).round(3).tolist()
        S['tables'][kk][a] = row
        P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) +
          f' | {row["n_unknown_cat"]:.2f} ({row["n_unknown_cat_min"]}-{row["n_unknown_cat_max"]}) | {row["acc_u_m2o"]:.3f}'
          f' | {row["cdec"]:.3f} ({row["cdec_w"]:.3f}) | {row["k2u"]:.2f}/{row["u2k"]:.2f} | {row["H_split"]}')
    raw = get(lambda r: r[kk]['OT_raw_otsu_cdec']['acc'])
    nb = get(lambda r: r[kk]['OT_info']['n_below'])
    s3 = get(lambda r: sum(x['step'] == 3 for x in r[kk]['OT_info']['log']))
    s4 = get(lambda r: sum(x['step'] == 4 for x in r[kk]['OT_info']['log']))
    nkn = get(lambda r: len(r[kk]['OT']['vmap']))
    S['tables'][kk]['otsu'] = dict(raw_cdec=float(raw.mean()), raw_cdec_split=raw.mean(1).round(3).tolist(),
                                   n_below_split=nb.mean(1).round(2).tolist(), n_step3=int(s3.sum()), n_step4=int(s4.sum()),
                                   n_known_final_split=nkn.mean(1).round(2).tolist(),
                                   cdec_split=get(lambda r: r[kk]['OT']['cdec']['acc']).mean(1).round(3).tolist())
    P(f'Otsu raw (step 2) cluster-decision acc {raw.mean():.3f}; OT final per split {S["tables"][kk]["otsu"]["cdec_split"]}; '
      f'clusters below Otsu threshold per split {nb.mean(1).round(2).tolist()}; final known clusters per split {nkn.mean(1).round(2).tolist()}; '
      f'step3 triggered {int(s3.sum())}x, step4 triggered {int(s4.sum())}x (over 18 runs)')

# ---------------------------------------------------------- Otsu detail (seed 0)
P('\n== e_j sorted, Otsu threshold, OT decision, T_adapt majority (seed 0) ==')
S['e_detail'] = {}
for K in KS:
    for sp in SPL:
        r = R[(sp, 0)][f'K{K}']
        rows = []
        for q in range(K):
            rows.append(dict(q=q, size=r['sizes'][q], maj=int(np.argmax(r['composition'][q])), cstar=r['cstar'][q],
                             e=r['e'][q], dec=r['OT']['vmap'].get(str(q), 'U'), grp=r['OT']['group'].get(str(q))))
        S['e_detail'][f'K{K}|{sp}'] = dict(exp_t=r['OT_info']['exp_t'], rows=rows, log=r['OT_info']['log'])
        P(f'K{K} {sp} exp(t) {r["OT_info"]["exp_t"]:.3f}: ' + ' '.join(
            f'[{x["q"]}:n{x["size"]} maj{x["maj"]} e{x["e"]:.3f} ->{x["dec"]}{"" if x["grp"] is None else "g" + str(x["grp"])}]'
            for x in sorted(rows, key=lambda x: x['e'])) + (f' log {r["OT_info"]["log"]}' if r['OT_info']['log'] else ''))

# ---------------------------------------------------------- merging diagnostics
P('\n== merging diagnostics (OT; T_adapt labels) ==')
S['merge'] = {}
for K in KS:
    kk = f'K{K}'
    tot = lambda f: int(sum(f(R[k][kk]['OT']['merge']) for k in R))
    d = dict(n_unknown_clusters=tot(lambda m: m['n_unknown_clusters']), n_groups=tot(lambda m: m['n_groups']),
             n_merged_groups=tot(lambda m: m['n_merged_groups']), n_mixed_groups=tot(lambda m: m['n_mixed_groups']),
             n_mixed_unknown_unknown=tot(lambda m: m['n_mixed_unknown_unknown']),
             n_groups_with_known_maj=tot(lambda m: m['n_groups_with_known_maj']),
             n_runs_with_mixed=int(sum(R[k][kk]['OT']['merge']['n_mixed_groups'] > 0 for k in R)),
             n_runs_single_group=int(sum(R[k][kk]['OT']['merge']['n_groups'] == 1 for k in R)),
             true_unknown_classes_mean=float(np.mean([R[k][kk]['OT']['merge']['n_true_unknown_majority_classes'] for k in R])))
    pur = [g['purity'] for k in R for g in R[k][kk]['OT']['merge']['groups'] if len(g['clusters']) >= 2]
    d['merged_group_purity_mean'] = float(np.mean(pur)) if pur else None
    # distance scale: unknown-cluster pairwise distances vs rho (same/different majority)
    same, diff = [], []
    for k in R:
        Dm = R[k][kk]['OT']['D_unknown']
        if not Dm:
            continue
        U = sorted(int(q) for q in R[k][kk]['OT']['group'])
        mj = [int(np.argmax(R[k][kk]['composition'][q])) for q in U]
        rho = R[k]['rho_s']
        for a in range(len(U)):
            for b in range(a + 1, len(U)):
                (same if mj[a] == mj[b] else diff).append(Dm[a][b] / rho)
    d['pair_D_over_rho_same_maj'] = dict(n=len(same), median=float(np.median(same)) if same else None,
                                         frac_le1=float(np.mean(np.array(same) <= 1)) if same else None)
    d['pair_D_over_rho_diff_maj'] = dict(n=len(diff), median=float(np.median(diff)) if diff else None,
                                         frac_le1=float(np.mean(np.array(diff) <= 1)) if diff else None)
    S['merge'][kk] = d
    P(f'K{K}: ' + json.dumps(d, ensure_ascii=False))
    for sp in SPL:
        r = R[(sp, 0)][kk]['OT']['merge']
        P(f'  {sp} s0 groups: ' + ' | '.join(f'g{g["g"]} cl{g["clusters"]} maj{g["maj_classes"]} comp{g["composition"]}' for g in r['groups']))

# ---------------------------------------------------------- comparisons (decisions 16-19)
comps = []
for K in (10, 15):
    comps.append((f'OT − OO [K={K}]', ('OT', K), ('OO', K), 'H'))
for K in KS:
    comps.append((f'OT − MO-noτ [K={K}]', ('OT', K), ('MOnotau', K), 'H'))
for K in (10, 15):
    comps.append((f'OT − OT-noMerge [K={K}]', ('OT', K), ('OTnoMerge', K), 'acc_unknown_clu'))
comps.append(('OT(K=10) − OO(K=5)', ('OT', 10), ('OO', 5), 'H'))
for K in KS:
    comps.append((f'OT − OT-noMin [K={K}]', ('OT', K), ('OTnoMin', K), 'H'))


def val(arm, K, m):
    return get(lambda r: r[f'K{K}'][arm]['eval'][m])


P('\n== paired comparisons (split-level bootstrap 95% CI, 10000, rng 0); primary metric judged, others descriptive ==')
S['comparisons'] = []
for nm, a, b, pm in comps:
    bb = boot(val(*a, pm) - val(*b, pm))
    bb.update(name=nm, metric=pm, verdict=word(bb))
    bb['other'] = {}
    for m in MET:
        if m == pm:
            continue
        o = boot(val(*a, m) - val(*b, m))
        bb['other'][m] = dict(mean=o['mean'], lo=o['lo'], hi=o['hi'])
    S['comparisons'].append(bb)
    P(f'{nm} [{pm}]: {bb["mean"]:+.4f} [{bb["lo"]:+.4f}, {bb["hi"]:+.4f}] runs +/0/- {bb["n_pos"]}/{bb["n_zero"]}/{bb["n_neg"]} '
      f'per split {bb["per_split"]} -> {bb["verdict"]} | other ' +
      ' '.join(f'{m} {v["mean"]:+.3f}[{v["lo"]:+.3f},{v["hi"]:+.3f}]' for m, v in bb['other'].items()))

# ---------------------------------------------------------- runtime
t = np.array([R[k]['t_total'] for k in R])
tk = {K: float(np.mean([R[k][f'K{K}']['t'] for k in R])) for K in KS}
S['runtime'] = dict(per_job_mean=float(t.mean()), per_job_max=float(t.max()), per_K_mean=tk)
P('\nruntime per job mean %.2fs max %.2fs; per K mean' % (t.mean(), t.max()), {K: round(v, 3) for K, v in tk.items()})
json.dump(S, open(f'{OUT}/summary_v34_cs.json', 'w'), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, 'item') else str(o))
open(f'{OUT}/summary_v34_cs.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
