"""Summaries, reproduction checks and split-level paired bootstrap for v32-cs."""
import json
import numpy as np

OUT = '/projects/sandbox/v32-cs'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
MET = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']
R = {(sp, s): json.load(open(f'{OUT}/runs/{sp}_s{s}.json')) for sp in SPL for s in SEEDS}
lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))
S = {}


def get(path):
    """path: callable(run) -> value. Returns array (6 splits, 3 seeds)."""
    return np.array([[path(R[(sp, s)]) for s in SEEDS] for sp in SPL], float)


def boot(diff):
    m = diff.mean(1)                           # per split seed-mean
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


# ---------------------------------------------------------- reproduction checks
ph = json.load(open('/projects/sandbox/enc-cs-v1/posthoc_input_cs_v1.json'))
err = 0.0
for sp in SPL:
    for s in SEEDS:
        a = ph[f'{sp}|K5|A'][s]
        b = R[(sp, s)]['K5']['M0']
        for m in MET:
            err = max(err, abs(a['eval'][m] - b['eval'][m]))
        for m in ('purity', 'match_correct', 'match_equals_D'):
            err = max(err, abs(a['diag'][m] - b['diag'][m]))
S['repro_M0_maxabs'] = err
P(f'M0 K5 vs posthoc_input_cs_v1 (18 runs, eval+purity+match): max |diff| = {err:.3g}')
Hp = np.mean([ph[f'{sp}|K5|A'][s]['eval']['H'] for sp in SPL for s in SEEDS])
P(f'  posthoc mean H {Hp:.4f}; ours {get(lambda r: r["K5"]["M0"]["eval"]["H"]).mean():.4f}')
err2, eh = 0.0, []
for sp in SPL:
    for s in SEEDS:
        a = json.load(open(f'/projects/sandbox/enc-cs-v1/runs/{sp}_s{s}.json'))['A|K5']
        b = R[(sp, s)]['E_full']['M0']
        eh.append((a['eval']['H'], b['eval']['H']))
        err2 = max(err2, max(abs(a['eval'][m] - b['eval'][m]) for m in MET),
                   abs(a['rounds'][0]['purity'] - b['diag']['purity']))
S['repro_Efull_maxabs'] = err2
P(f'E-full (v3.1 A, K5) vs enc-cs-v1 runs A|K5: max |diff| = {err2:.3g}; mean H enc-cs-v1 {np.mean([x[0] for x in eh]):.4f} ours {np.mean([x[1] for x in eh]):.4f}')
idm = max(max(R[k]['K5']['energy_identity_maxerr'], R[k]['Krule']['energy_identity_maxerr']) for k in R)
S['energy_identity_maxerr'] = idm
P(f'energy(1-cos) == ||mean diff||^2 identity: max err {idm:.3g}')

# ---------------------------------------------------------- K_rule
P('\nK_s / K_t per split (seeds 0,1,2):')
S['K'] = {}
for sp in SPL:
    ks = [R[(sp, s)]['K_s'] for s in SEEDS]
    S['K'][sp] = dict(K_s=ks, K_t=[k + 1 for k in ks], sil={s: R[(sp, s)]['silhouette'] for s in SEEDS})
    sil0 = R[(sp, 0)]['silhouette']
    P(f'  {sp}: K_s {ks} K_t {[k + 1 for k in ks]} | sil seed0 ' + ' '.join(f'{k}:{v:.3f}' for k, v in sil0.items()))

# ---------------------------------------------------------- main tables
ARMS = ['M0', 'M1', 'M1chord', 'M2_win', 'M2_rec', 'D_M0M1', 'D_M2_win', 'D_M2_rec']
S['tables'] = {}
for KK in ('K5', 'Krule'):
    P(f'\n== {KK}: mean over 18 runs (per-split seed-mean H in brackets) ==')
    P('arm | ' + ' | '.join(MET) + ' | purity | match_correct | match=D | H per split')
    S['tables'][KK] = {}
    for a in ARMS:
        row = {m: float(get(lambda r: r[KK][a]['eval'][m]).mean()) for m in MET}
        row['purity'] = float(get(lambda r: r[KK][a]['diag']['purity']).mean())
        row['match_correct'] = float(get(lambda r: r[KK][a]['diag']['match_correct']).mean())
        row['match_equals_D'] = float(get(lambda r: r[KK][a]['diag']['match_equals_D']).mean())
        row['H_split'] = get(lambda r: r[KK][a]['eval']['H']).mean(1).round(3).tolist()
        row['H_run_sd'] = float(get(lambda r: r[KK][a]['eval']['H']).std())
        S['tables'][KK][a] = row
        P(f'{a} | ' + ' | '.join(f'{row[m]:.3f}' for m in MET) +
          f' | {row["purity"]:.3f} | {row["match_correct"]:.2f} | {row["match_equals_D"]:.2f} | {row["H_split"]}')
    ne = get(lambda r: r[KK]['M2_win']['diag']['n_empty'])
    fr = get(lambda r: r[KK]['M2_win']['diag']['frac_reassigned'])
    P(f'M2 reassignment: mean frac windows moved {fr.mean():.3f} (max {fr.max():.3f}); empty clusters total {int(ne.sum())}')
    S['tables'][KK]['M2_reassign'] = dict(frac_mean=float(fr.mean()), frac_max=float(fr.max()), n_empty=int(ne.sum()))

# ---------------------------------------------------------- comparisons
H = lambda KK, a: get(lambda r: r[KK][a]['eval']['H'])
comps = []
for KK, lab in (('Krule', 'K_rule(主)'), ('K5', 'K=5(参考)')):
    comps += [(f'M1 − M0 [{lab}]', H(KK, 'M1') - H(KK, 'M0'), True),
              (f'M2逐窗口 − M1 [{lab}]', H(KK, 'M2_win') - H(KK, 'M1'), True),
              (f'M2记录级 − M2逐窗口 [{lab}]', H(KK, 'M2_rec') - H(KK, 'M2_win'), True),
              (f'M1-chord − M0 [{lab}](非登记)', H(KK, 'M1chord') - H(KK, 'M0'), False)]
for a, nm in (('M0', 'M0'), ('M1', 'M1'), ('M2_win', 'M2逐窗口'), ('M2_rec', 'M2记录级')):
    comps.append((f'{nm}: K_rule − K=5', H('Krule', a) - H('K5', a), True))
P('\n== paired comparisons on H (split-level bootstrap 95% CI, 10000, rng 0) ==')
S['comparisons'] = []
for nm, dif, reg in comps:
    b = boot(dif)
    b.update(name=nm, registered=reg, verdict=word(b) if reg else '(非登记,不判定)')
    S['comparisons'].append(b)
    P(f'{nm}: {b["mean"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] runs +/0/- {b["n_pos"]}/{b["n_zero"]}/{b["n_neg"]} '
      f'per split {b["per_split"]} -> {b["verdict"]}')

# ---------------------------------------------------------- encoder diagnosis
P('\n== encoder diagnosis (K=5) ==')
enc_rows = dict(short_M0=lambda r: r['short_M0']['M0'], E_short=lambda r: r['E_short']['M0'],
                full_M0=lambda r: r['K5']['M0'], E_full_noRC=lambda r: r['E_full_noRC']['M0'],
                E_full_v31A=lambda r: r['E_full']['M0'])
S['encoder'] = {}
for nm, f in enc_rows.items():
    pu = get(lambda r: f(r)['diag']['purity'])
    h = get(lambda r: f(r)['eval']['H'])
    S['encoder'][nm] = dict(purity=float(pu.mean()), H=float(h.mean()), purity_split=pu.mean(1).round(3).tolist(),
                            H_split=h.mean(1).round(3).tolist(),
                            **{m: float(get(lambda r: f(r)['eval'][m]).mean()) for m in MET[1:]})
    P(f'{nm}: purity {pu.mean():.3f} H {h.mean():.3f} | purity/split {pu.mean(1).round(3).tolist()} H/split {h.mean(1).round(3).tolist()}')
S['encoder_comp'] = []
for nm, a, b in (('E-short − S特征M0', 'E_short', 'short_M0'), ('E-full-noRC − 全特征M0', 'E_full_noRC', 'full_M0'),
                 ('E-full(v3.1 A) − 全特征M0', 'E_full_v31A', 'full_M0')):
    for met in ('purity', 'H'):
        fa, fb = enc_rows[a], enc_rows[b]
        if met == 'purity':
            dif = get(lambda r: fa(r)['diag']['purity']) - get(lambda r: fb(r)['diag']['purity'])
        else:
            dif = get(lambda r: fa(r)['eval']['H']) - get(lambda r: fb(r)['eval']['H'])
        bb = boot(dif)
        bb.update(name=f'{nm} [{met}]', not_lower=bb['mean'] >= 0)
        S['encoder_comp'].append(bb)
        P(f'{nm} [{met}]: {bb["mean"]:+.4f} [{bb["lo"]:+.4f}, {bb["hi"]:+.4f}] runs +/0/- {bb["n_pos"]}/{bb["n_zero"]}/{bb["n_neg"]} '
          f'per split {bb["per_split"]} not_lower={bb["not_lower"]}')
h1 = S['encoder_comp'][0]['not_lower'] or S['encoder_comp'][2]['not_lower']
S['H1_supported'] = bool(h1)
P('H1 supported (rule 21):', h1)
tt = {nm: float(get(lambda r: r[nm]['t']).mean()) for nm in ('E_short', 'E_full_noRC', 'E_full')}
P('encoder arm time per run (s):', {k: round(v, 1) for k, v in tt.items()})

# ---------------------------------------------------------- impeller 1
P('\n== 50% impeller 1 T_eval windows: unknown recall per split (seed-mean) ==')
S['imp1'] = {}
for KK in ('K5', 'Krule'):
    for a in ('M0', 'M1', 'M2_win', 'M2_rec', 'D_M0M1'):
        v = get(lambda r: r[KK][a]['imp1']['rec_unknown'])
        S['imp1'][f'{KK}|{a}'] = dict(mean=float(v.mean()), split=v.mean(1).round(3).tolist())
        P(f'{KK} {a}: mean {v.mean():.3f} split {v.mean(1).round(3).tolist()}')
    ns = [R[(sp, 0)][KK]['M0']['imp1']['n'] for sp in SPL]
P('impeller-1 T_eval n per split:', ns)
for sp in SPL:
    P(f'  {sp} seed0 K5 M0 clusters {R[(sp, 0)]["K5"]["M0"]["imp1"]["clusters"]} vmap-known? '
      f'M2_rec clusters {R[(sp, 0)]["K5"]["M2_rec"]["imp1"]["clusters"]}')
S['t_run'] = dict(mean=float(np.mean([R[k]['t_total'] for k in R])), max=float(np.max([R[k]['t_total'] for k in R])),
                  nonenc_mean=float(np.mean([R[k]['t_nonenc'] for k in R])))
P('\nper-run time', S['t_run'])
json.dump(S, open(f'{OUT}/summary_v32_cs.json', 'w'), ensure_ascii=False, indent=1)
open(f'{OUT}/summary_v32_cs.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
