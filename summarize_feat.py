import csv, glob, json
import numpy as np
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
MET = ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu', 'nmi')
B = {'osbp': 'OSBP', 'dann': 'DANN', 'dcc': 'DCC', 'ovanet': 'OVANet', 'msp': 'MSP', 'maha': 'MAHA'}
F = {}
for p in glob.glob('/projects/sandbox/cmp-feat/runs/*.json'):
    d = json.load(open(p))
    for m in B:
        r = d[m]; F[(r['task'], B[m] + '(特征)', r['split'], r['seed'])] = r
assert len(F) == 216
R = {}
for r in csv.DictReader(open('/projects/sandbox/fig-cmp/runs_metrics.csv', encoding='utf-8')):
    R[(r['task'], r['method'], r['split'], int(r['seed']))] = {k: float(r[k]) for k in MET}


def get(t, m, sp, s):
    return F[(t, m, sp, s)] if (t, m, sp, s) in F else R[(t, m, sp, s)]


def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cmp(t, a, b, k):
    ps = []
    for sp in SPL:
        ds = [get(t, a, sp, s)[k] - get(t, b, sp, s)[k] for s in (0, 1, 2)]
        ds = [v for v in ds if np.isfinite(v)]
        if ds:
            ps.append(float(np.mean(ds)))
    lo, hi = boot(ps)
    return dict(mean=float(np.mean(ps)), lo=lo, hi=hi, n_splits=len(ps),
                verdict='优于' if lo > 0 else ('不如' if hi < 0 else '未见差异'))


out, L = {}, []
for t in ('50', '75'):
    L.append(f'== {t} % (seeds 0-2, 18 runs) ==')
    ms = ['v1', 'v2', 'v3'] + [v + '(特征)' for v in B.values()]
    sig = {'OSBP': 'OSBP', 'DANN': 'DANN', 'DCC': 'DCC', 'OVANet': 'OVANet'}
    for m in ms:
        ev = [get(t, m, sp, s) for sp in SPL for s in (0, 1, 2)]
        row = {k: float(np.nanmean([e[k] for e in ev])) for k in MET}
        out[f'{t}|{m}'] = row
        L.append(f'{m:12s} ' + ' '.join(f'{k} {row[k]:.3f}' for k in MET))
    for m in ('v1', 'v2', 'v3'):
        for b in B.values():
            for k in ('H', 'acc_unknown_clu'):
                c = cmp(t, m, b + '(特征)', k); out[f'{t}|{m}-{b}(特征)|{k}'] = c
                L.append(f'  {m} - {b}(特征) {k:16s} {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}] {c["verdict"]}')
    for b in sig:
        if (t, b, 'C1_folda', 0) in R:
            c = cmp(t, b + '(特征)', b, 'H'); out[f'{t}|{b}(特征)-{b}|H'] = c
            L.append(f'  描述 {b}(特征) - {b}(信号) H {c["mean"]:+.3f} [{c["lo"]:+.3f}, {c["hi"]:+.3f}]')
json.dump(out, open('/projects/sandbox/cmp-feat/summary_feat.json', 'w'), ensure_ascii=False, indent=1)
open('/projects/sandbox/cmp-feat/summary_feat.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
