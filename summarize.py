import json
import numpy as np

R = json.load(open('/projects/sandbox/feat-cs-v1/baseline_cs_v1.json'))
res = R['results']
SPL = list(res)
VAR = list(res[SPL[0]])
MET = ['acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi']
lines = []


def P(s=''):
    lines.append(s)
    print(s)


def per_split(v, krule, mode, m):
    out = []
    for sp in SPL:
        runs = res[sp][v]['runs'][krule]
        if mode in ('deploy', 'D'):
            out.append(np.mean([r[mode][m] for r in runs]))
        else:
            out.append(np.mean([r[m] for r in runs]))
    return np.array(out)


summary = {}
for krule in ('oracleK', 'silK'):
    for mode in ('deploy', 'D'):
        P(f'\n### {krule} {mode}  (mean over 6 splits [min, max]; each split = mean of seeds 0,1,2)')
        P('| variant | n | ' + ' | '.join(MET) + ' | purity_adapt | match_correct | K |')
        P('|' + '---|' * (len(MET) + 5))
        for v in VAR:
            cells = []
            for m in MET:
                a = per_split(v, krule, mode, m)
                summary[f'{v}|{krule}|{mode}|{m}'] = a.tolist()
                cells.append(f'{a.mean():.3f} [{a.min():.2f}, {a.max():.2f}]')
            pu = per_split(v, krule, None, 'purity_adapt')
            mc = per_split(v, krule, None, 'match_correct')
            K = per_split(v, krule, None, 'K')
            summary[f'{v}|{krule}|purity'] = pu.tolist()
            summary[f'{v}|{krule}|match_correct'] = mc.tolist()
            summary[f'{v}|{krule}|K'] = K.tolist()
            P(f'| {v} | {res[SPL[0]][v]["n_feat"]} | ' + ' | '.join(cells) +
              f' | {pu.mean():.3f} | {mc.mean():.2f} | {K.mean():.2f} |')

P('\n### alignment diagnostic (cosine of source labelled class mean vs T_adapt same-class mean; uses T_adapt labels)')
P('| variant | cos(k0,k0) | cos(k1,k1) | cos(s0,t1) | cos(s1,t0) |')
P('|---|---|---|---|---|')
for v in VAR:
    a = {k: np.array([res[sp][v]['align'][k] for sp in SPL]) for k in res[SPL[0]][v]['align']}
    ks = list(a)
    P(f'| {v} | ' + ' | '.join(f'{a[k].mean():.3f} [{a[k].min():.2f}, {a[k].max():.2f}]' for k in ks) + ' |')

P('\n### per split, full|none and full|coral, oracleK deploy / D: H, acc_known, rec_unknown, acc_u, nmi, match_correct, purity')
for v in ('full|none', 'full|coral', 'R_only|none', 'A_only|none'):
    for sp in SPL:
        runs = res[sp][v]['runs']['oracleK']
        dep = {m: np.mean([r['deploy'][m] for r in runs]) for m in MET}
        D = {m: np.mean([r['D'][m] for r in runs]) for m in MET}
        mc = [r['match_correct'] for r in runs]
        P(f'{v:14s} {sp}: deploy H {dep["H"]:.3f} ak {dep["acc_known"]:.3f} ru {dep["rec_unknown"]:.3f} '
          f'au {dep["acc_unknown_clu"]:.3f} nmi {dep["nmi"]:.3f} | D H {D["H"]:.3f} ak {D["acc_known"]:.3f} '
          f'ru {D["rec_unknown"]:.3f} au {D["acc_unknown_clu"]:.3f} | match {mc} purity {np.mean([r["purity_adapt"] for r in runs]):.3f}')

P('\n### silhouette-chosen K per split/seed (full|none, full|coral)')
for v in ('full|none', 'full|coral', 'R_only|none'):
    P(v + ': ' + ', '.join(f'{sp}:{[r["K"] for r in res[sp][v]["runs"]["silK"]]}' for sp in SPL))
json.dump(summary, open('/projects/sandbox/feat-cs-v1/summary_cs_v1.json', 'w'))
open('/projects/sandbox/feat-cs-v1/summary_cs_v1.md', 'w').write('\n'.join(lines))
