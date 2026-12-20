import glob, json, csv, numpy as np
SPL = [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']
R = {(d['task'], d['split'], d['seed']): d for d in (json.load(open(p)) for p in glob.glob('runs/*.json'))}
assert len(R) == 36
C = {(r['task'], r['method'], r['split'], int(r['seed'])): r for r in csv.DictReader(open('/projects/sandbox/fig-cmp/runs_metrics.csv', encoding='utf-8'))}
def get(t, m, sp, s, k):
    return R[(t, sp, s)][m][k] if m in ('CE', 'PLz', 'PLcat') else float(C[(t, m, sp, s)][k])
def boot(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0); mm = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))
out, L = {}, []
for t in ('50', '75'):
    assert all(R[(t, sp, s)]['v1_check']['H'] == get(t, 'v1', sp, s, 'H') for sp in SPL for s in (0, 1, 2)), 'v1 mismatch'
    L.append(f'== 100 -> {t} % (seeds 0-2)')
    for m in ('v1', 'v2', 'CE', 'PLz', 'PLcat'):
        row = {k: float(np.mean([get(t, m, sp, s, k) for sp in SPL for s in (0, 1, 2)])) for k in ('acc_known', 'rec_unknown', 'H', 'acc_unknown_clu')}
        out[f'{t}|{m}'] = row
        L.append(f"  {m:6s} acc_k {row['acc_known']:.3f} rec_u {row['rec_unknown']:.3f} H {row['H']:.3f} clu {row['acc_unknown_clu']:.3f}")
    for a, b in (('CE', 'v1'), ('PLz', 'v1'), ('PLcat', 'v1'), ('PLcat', 'v2')):
        for k in ('H', 'acc_unknown_clu'):
            ps = [np.mean([get(t, a, sp, s, k) - get(t, b, sp, s, k) for s in (0, 1, 2)]) for sp in SPL]
            lo, hi = boot(ps); v = '优于' if lo > 0 else ('不如' if hi < 0 else '未见差异')
            out[f'{t}|{a}-{b}|{k}'] = (float(np.mean(ps)), lo, hi, v)
            L.append(f'    {a} - {b} {k:16s} {np.mean(ps):+.3f} [{lo:+.3f}, {hi:+.3f}] {v}')
json.dump(out, open('summary_cnn.json', 'w'), ensure_ascii=False, indent=1); open('summary_cnn.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
