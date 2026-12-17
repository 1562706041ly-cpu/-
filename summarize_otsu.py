import glob, json, csv, numpy as np
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
R = {}
for p in glob.glob('runs/*.json'):
    d = json.load(open(p))
    for m, r in d.items():
        R[(r['task'], m, r['split'], r['seed'])] = r
V1 = {(r['task'], r['split'], int(r['seed'])): {k: float(r[k]) for k in ('H', 'acc_unknown_clu', 'acc_known', 'rec_unknown')}
      for r in csv.DictReader(open('/projects/sandbox/fig-cmp/runs_metrics.csv', encoding='utf-8')) if r['method'] == 'v1'}
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0); m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def cmp(f, g):
    ps = [np.nanmean([f(sp, s) - g(sp, s) for s in (0, 1, 2)]) for sp in SPL]
    ps = [p for p in ps if np.isfinite(p)]
    lo, hi = boot(ps); return float(np.mean(ps)), lo, hi
L, out = [], {}
NM = {'osbp': 'OSBP', 'dann': 'DANN', 'ovanet': 'OVANet', 'msp': 'MSP', 'maha': 'MAHA'}
for t in ('50', '75'):
    L.append(f'== {t} %   (v1: H {np.mean([V1[(t, sp, s)]["H"] for sp in SPL for s in (0,1,2)]):.3f}, clu {np.mean([V1[(t, sp, s)]["acc_unknown_clu"] for sp in SPL for s in (0,1,2)]):.3f})')
    for m in NM:
        g = lambda rule, k: np.nanmean([R[(t, m, sp, s)][rule][k] for sp in SPL for s in (0, 1, 2)])
        d1 = cmp(lambda sp, s: R[(t, m, sp, s)]['otsu']['H'], lambda sp, s: R[(t, m, sp, s)]['orig']['H'])
        d2 = cmp(lambda sp, s: V1[(t, sp, s)]['H'], lambda sp, s: R[(t, m, sp, s)]['otsu']['H'])
        d3 = cmp(lambda sp, s: V1[(t, sp, s)]['acc_unknown_clu'], lambda sp, s: R[(t, m, sp, s)]['otsu']['acc_unknown_clu'])
        out[f'{t}|{m}'] = dict(orig={k: g('orig', k) for k in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')},
                               otsu={k: g('otsu', k) for k in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')},
                               otsu_minus_orig_H=d1, v1_minus_otsu_H=d2, v1_minus_otsu_clu=d3)
        o = out[f'{t}|{m}']
        L.append(f"{NM[m]:7s} orig H {o['orig']['H']:.3f} (acck {o['orig']['acc_known']:.3f} recu {o['orig']['rec_unknown']:.3f}) | "
                 f"otsu H {o['otsu']['H']:.3f} (acck {o['otsu']['acc_known']:.3f} recu {o['otsu']['rec_unknown']:.3f} clu {o['otsu']['acc_unknown_clu']:.3f}) | "
                 f"otsu-orig {d1[0]:+.3f} [{d1[1]:+.3f},{d1[2]:+.3f}] | v1-otsu H {d2[0]:+.3f} [{d2[1]:+.3f},{d2[2]:+.3f}] clu {d3[0]:+.3f} [{d3[1]:+.3f},{d3[2]:+.3f}]")
json.dump(out, open('summary_otsu.json', 'w'), indent=1); open('summary_otsu.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
