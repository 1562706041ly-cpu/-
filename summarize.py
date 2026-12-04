import json
import glob
import numpy as np

OUT = '/projects/sandbox/enc-cs-v1'
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
SEEDS = (0, 1, 2)
ARMS = ['A', 'A_ns', 'B', 'B_ns', 'C', 'C_ns', 'D']
MET = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi']
KS = (5, 7)

runs = {(o['split'], o['seed']): o for o in (json.load(open(f)) for f in glob.glob(f'{OUT}/runs/*.json'))}
assert len(runs) == 18, len(runs)
bl = json.load(open(f'{OUT}/baseline_nonet_cs_v1.json'))


def val(arm, K, sp, s, m):
    if arm == 'BL':
        return bl[f'{sp}|K{K}'][s]['deploy'][m]
    return runs[(sp, s)][f'{arm}|K{K}']['eval'][m]


def boot(dsplit, n=10000):
    g = np.random.default_rng(0)
    idx = g.integers(0, len(dsplit), (n, len(dsplit)))
    b = np.asarray(dsplit)[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


S = dict(per_split={}, mean={}, diffs={}, rounds={}, align={}, misc={})
lines = []
P = lines.append
for K in KS:
    P(f'\n## K = {K}\n')
    P('| setting | ' + ' | '.join(MET) + ' | H per split (C1a C1b C2a C2b C3a C3b) | H min–max over 18 runs |')
    P('|---|' + '---|' * (len(MET) + 2))
    for arm in ['BL'] + ARMS:
        ps = {m: [float(np.mean([val(arm, K, sp, s, m) for s in SEEDS])) for sp in SPL] for m in MET}
        allH = [val(arm, K, sp, s, 'H') for sp in SPL for s in SEEDS]
        S['per_split'][f'{arm}|K{K}'] = ps
        S['mean'][f'{arm}|K{K}'] = {m: float(np.mean(ps[m])) for m in MET}
        P(f'| {arm} | ' + ' | '.join(f'{np.mean(ps[m]):.3f}' for m in MET) + ' | ' +
          ' '.join(f'{x:.3f}' for x in ps['H']) + f' | {min(allH):.3f}–{max(allH):.3f} |')
    P('\n**Paired differences (split-level bootstrap 95 % CI, 6 splits; "higher" = runs out of 18 with a > b, ties counted separately)**\n')
    P('| comparison | metric | mean diff | 95 % CI | higher / tie / lower (18) |')
    P('|---|---|---|---|---|')
    for a, b in (('C', 'B'), ('B', 'A'), ('C', 'C_ns'), ('A', 'A_ns'), ('B', 'B_ns'), ('C', 'BL'), ('B', 'BL'), ('A', 'BL'),
                 ('D', 'C'), ('C', 'A')):
        for m in MET:
            dsp = [np.mean([val(a, K, sp, s, m) - val(b, K, sp, s, m) for s in SEEDS]) for sp in SPL]
            dr = np.array([val(a, K, sp, s, m) - val(b, K, sp, s, m) for sp in SPL for s in SEEDS])
            lo, hi = boot(dsp)
            S['diffs'][f'{a}-{b}|K{K}|{m}'] = dict(mean=float(np.mean(dsp)), ci=[lo, hi], per_split=[float(x) for x in dsp],
                                                   higher=int((dr > 1e-12).sum()), tie=int((np.abs(dr) <= 1e-12).sum()),
                                                   lower=int((dr < -1e-12).sum()))
            if m in ('H', 'nmi', 'acc_known', 'rec_unknown') or (m == 'acc_unknown_clu'):
                x = S['diffs'][f'{a}-{b}|K{K}|{m}']
                P(f'| {a} − {b} | {m} | {x["mean"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {x["higher"]} / {x["tie"]} / {x["lower"]} |')
    # rounds
    P('\n**Per-round diagnostics (mean over 18 runs; T_adapt labels, diagnostic only)**\n')
    for arm in ['B', 'C', 'D', 'C_ns', 'B_ns']:
        keys = ['pl_acc', 'pl_bin_acc', 'match_correct', 'purity', 'agree_prev', 'head_pl_acc', 'excluded_frac', 'n_small', 'mean_w']
        cur = {k: [] for k in keys}
        for r in range(8):
            for k in keys:
                v = [runs[(sp, s)][f'{arm}|K{K}']['rounds'][r].get(k, np.nan) for sp in SPL for s in SEEDS]
                cur[k].append(float(np.nanmean(v)) if not np.all(np.isnan(v)) else None)
        fin = [runs[(sp, s)][f'{arm}|K{K}']['final_adapt']['pl_acc'] for sp in SPL for s in SEEDS]
        r1 = np.array([runs[(sp, s)][f'{arm}|K{K}']['rounds'][0]['pl_acc'] for sp in SPL for s in SEEDS])
        r8 = np.array([runs[(sp, s)][f'{arm}|K{K}']['rounds'][7]['pl_acc'] for sp in SPL for s in SEEDS])
        dsp = [np.mean([runs[(sp, s)][f'{arm}|K{K}']['rounds'][7]['pl_acc'] - runs[(sp, s)][f'{arm}|K{K}']['rounds'][0]['pl_acc']
                        for s in SEEDS]) for sp in SPL]
        mc1 = [runs[(sp, s)][f'{arm}|K{K}']['rounds'][0]['match_correct'] for sp in SPL for s in SEEDS]
        mc8 = [runs[(sp, s)][f'{arm}|K{K}']['rounds'][7]['match_correct'] for sp in SPL for s in SEEDS]
        S['rounds'][f'{arm}|K{K}'] = dict(curves=cur, final_head_pl_acc=float(np.mean(fin)),
                                          pl_rise_mean=float(np.mean(r8 - r1)), pl_rise_ci=boot(dsp),
                                          n_rise=int((r8 > r1 + 1e-12).sum()), n_fall=int((r8 < r1 - 1e-12).sum()),
                                          both_match_r1=int(sum(m == 2 for m in mc1)), both_match_r8=int(sum(m == 2 for m in mc8)))
        P(f'*{arm}*: ' + '; '.join(f'{k} ' + ' '.join('—' if x is None else f'{x:.3f}' for x in cur[k]) for k in
                                    ['pl_acc', 'pl_bin_acc', 'match_correct', 'purity', 'agree_prev', 'head_pl_acc', 'excluded_frac']) +
          f'; final head pl_acc {np.mean(fin):.3f}; round8−round1 pl_acc {np.mean(r8 - r1):+.3f} CI [{boot(dsp)[0]:+.3f}, {boot(dsp)[1]:+.3f}],'
          f' rise/fall {int((r8 > r1 + 1e-12).sum())}/{int((r8 < r1 - 1e-12).sum())}; runs with both matches correct: round1 {sum(m == 2 for m in mc1)}, round8 {sum(m == 2 for m in mc8)}\n')
    a1 = [runs[(sp, s)][f'A|K{K}']['rounds'][0] for sp in SPL for s in SEEDS]
    a1n = [runs[(sp, s)][f'A_ns|K{K}']['rounds'][0] for sp in SPL for s in SEEDS]
    S['misc'][f'K{K}'] = dict(A_match_correct=[x['match_correct'] for x in a1], A_ns_match_correct=[x['match_correct'] for x in a1n],
                              A_purity=float(np.mean([x['purity'] for x in a1])), A_n_small=[x['n_small'] for x in a1],
                              A_pl_acc=float(np.mean([x['pl_acc'] for x in a1])), A_ns_pl_acc=float(np.mean([x['pl_acc'] for x in a1n])),
                              A_match_eq_D=int(sum(x['match_equals_D'] for x in a1)), A_ns_match_eq_D=int(sum(x['match_equals_D'] for x in a1n)))
    P(f'A round-1 (step 1000): match_correct distribution (0/1/2) {np.bincount([x["match_correct"] for x in a1], minlength=3).tolist()}, '
      f'A_ns {np.bincount([x["match_correct"] for x in a1n], minlength=3).tolist()}; match = D in {S["misc"][f"K{K}"]["A_match_eq_D"]}/18 (A_ns {S["misc"][f"K{K}"]["A_ns_match_eq_D"]}/18); '
      f'purity {S["misc"][f"K{K}"]["A_purity"]:.3f}; pl_acc A {S["misc"][f"K{K}"]["A_pl_acc"]:.3f} / A_ns {S["misc"][f"K{K}"]["A_ns_pl_acc"]:.3f}; '
      f'runs with ≥1 cluster < 2 %: {sum(x["n_small"] > 0 for x in a1)}/18')
    # baseline match
    blm = [bl[f'{sp}|K{K}'][s]['match_correct'] for sp in SPL for s in SEEDS]
    P(f'\nfeat-cs-v1 baseline match_correct distribution {np.bincount(blm, minlength=3).tolist()}, purity {np.mean([bl[f"{sp}|K{K}"][s]["purity_adapt"] for sp in SPL for s in SEEDS]):.3f}\n')

# alignment
P('\n## Alignment (mean over 18 runs; diagnostic)\n')
AK = ['cos_z_k0', 'cos_z_k1', 'cos_zt_k0', 'cos_zt_k1', 'nn_acc_z', 'nn_acc_zt', 'shift_rel', 'bias_rel', 'cos_ztw_k0', 'cos_ztw_k1']
P('| stage | ' + ' | '.join(AK) + ' |')
P('|---|' + '---|' * len(AK))
stages = [('input', lambda o: o['align_input']), ('step0', lambda o: o['align_step0']), ('step1000', lambda o: o['align_step1000'])]
for K in KS:
    for arm in ['B', 'C', 'D', 'C_ns', 'B_ns']:
        stages.append((f'end {arm} K{K}', lambda o, a=arm, k=K: o[f'{a}|K{k}']['align_end']))
for name, f in stages:
    v = {k: float(np.mean([f(runs[(sp, s)])[k] for sp in SPL for s in SEEDS])) for k in AK}
    S['align'][name] = v
    P(f'| {name} | ' + ' | '.join(f'{v[k]:.3f}' for k in AK) + ' |')
tt = [runs[(sp, s)]['t_total'] for sp in SPL for s in SEEDS]
S['misc']['time_per_job_s'] = [float(min(tt)), float(np.mean(tt)), float(max(tt))]
P(f'\njob time (s) min/mean/max {min(tt):.0f}/{np.mean(tt):.0f}/{max(tt):.0f}')
json.dump(S, open(f'{OUT}/summary_enc_cs_v1.json', 'w'), indent=1)
open(f'{OUT}/summary_enc_cs_v1.md', 'w').write('# enc-cs-v1 summary (auto-generated by summarize.py)\n' + '\n'.join(lines) + '\n')
print('\n'.join(lines))
