import json, glob, collections, numpy as np
from scipy.stats import spearmanr
NR = 20
DS = [('100to', 'pump'), ('2000to', 'motor'), ('g3000', 'gearM'), ('h40', 'HUST'), ('mcc5H', 'gearH')]
ds = lambda u: next(n for p, n in DS if u.startswith(p))
RUN = collections.defaultdict(dict)
for f in glob.glob('runs/*.json'):
    d = json.load(open(f)); RUN[d['unit']][d['seed']] = d
units = sorted(RUN); assert len(units) == 54 and all(len(RUN[u]) == 3 for u in units)
CTRL = {'W1': 'R1', 'W2W': 'R2', 'W2S': 'R3'}
def nan(x): return np.nan if x is None else x
def arm(u, s, a, m):
    v = RUN[u][s]['var']
    if a in ('R1', 'R2', 'R3'):
        x = np.array([nan(v[f'{a}_{r}'][m]) for r in range(NR)], float); ok = ~np.isnan(x)
        return (x[ok].mean() if ok.any() else np.nan), int(ok.sum())
    return float(nan(v[a][m])), None
def paired(us, a, b, m):
    """unit-level diffs over common valid seeds"""
    out = []
    for u in us:
        dd = [arm(u, s, a, m)[0] - arm(u, s, b, m)[0] for s in range(3)]
        dd = [x for x in dd if not np.isnan(x)]
        if dd: out.append(np.mean(dd))
    return np.array(out)
def unitmean(us, a, m):
    return np.array([np.nanmean([arm(u, s, a, m)[0] for s in range(3)]) for u in us])
def boot(x, lv):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 100 * lv / 2), np.percentile(b, 100 * (1 - lv / 2))
def pctl(us, a, m):
    p = []
    for u in us:
        for s in range(3):
            v = RUN[u][s]['var']; c = nan(v[a][m])
            x = np.array([nan(v[f'{CTRL[a]}_{r}'][m]) for r in range(NR)], float); x = x[~np.isnan(x)]
            if not np.isnan(c) and len(x): p.append((x < c).mean() + 0.5 * (x == c).mean())
    return np.mean(p)
fmt = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]'
L = ['# p2 汇总（register-p2 @ 62abdf5；单元 = 共同有效种子的均值；配对自助 10000 次，default_rng(0)）', '']
verdict = {}
groups = {'all': units}
for u in units: groups.setdefault(ds(u), []).append(u)
for g, us in groups.items():
    L += [f'## {g}（{len(us)} 个单元）', '', '| 指标 | F0 | W1 | W2-S | W2-W | R1 | R2 | R3 |', '|---|---|---|---|---|---|---|---|']
    for m in ('H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'clu_cond', 'nmi', 'ari', 'kerr', 'shift'):
        row = []
        for a in ('F0', 'W1', 'W2S', 'W2W', 'R1', 'R2', 'R3'):
            if m == 'shift' and a not in ('F0', 'W1', 'R1'): row.append('—'); continue
            row.append(f'{np.nanmean(unitmean(us, a, m)):.3f}')
        L.append(f'| {m} | ' + ' | '.join(row) + ' |')
    L += ['', '| 候选 | A_cond − F0 (98.33 %) | A_cond − 随机 (98.33 %) | A_cond − F0 (95 %) | 分位 | ΔARI | Δ|K̂−3| | ΔH | Δ总体未知聚类 | 有效单元 | 通过 |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for a in ('W1', 'W2W', 'W2S'):
        d0 = paired(us, a, 'F0', 'clu_cond'); dr = paired(us, a, CTRL[a], 'clu_cond')
        r0, rr, r95 = boot(d0, 0.05 / 3), boot(dr, 0.05 / 3), boot(d0, 0.05)
        dA, dK, dH, dU = [paired(us, a, 'F0', m).mean() for m in ('ari', 'kerr', 'H', 'acc_unknown_clu')]
        ok = r0[1] > 0 and rr[1] > 0 and dA >= -0.01 and dK <= 0.25
        if a == 'W1': ok = ok and dH >= -0.01 and dU >= 0
        verdict[(g, a)] = ok
        L.append(f'| {a} | {fmt(r0)} | {fmt(rr)} | {fmt(r95)} | {pctl(us, a, "clu_cond"):.2f} | {dA:+.3f} | {dK:+.3f} | {dH:+.3f} | {dU:+.3f} | {len(d0)}/{len(dr)} | {"是" if ok else "否"} |')
    dx = paired(us, 'W2S', 'W2W', 'clu_cond')
    L += ['', f'探索性：A_cond(W2-S) − A_cond(W2-W) = {fmt(boot(dx, 0.05))}（95 %，{len(dx)} 个单元）', '']
# validity counts
nmiss = {a: sum(RUN[u][s]['var'][a]['clu_cond'] is None for u in units for s in range(3)) for a in ('F0', 'W1', 'W2S', 'W2W')}
rmiss = {c: sum(RUN[u][s]['var'][f'{c}_{r}']['clu_cond'] is None for u in units for s in range(3) for r in range(NR)) for c in ('R1', 'R2', 'R3')}
L += ['## 缺失', f'A_cond 缺失的运行数（共 162）：{nmiss}；随机重复缺失数（共 3240）：{rmiss}', '']
# H identity check for W2
hid = all(RUN[u][s]['var'][a][m] == RUN[u][s]['var']['F0'][m] for u in units for s in range(3) for a in ('W2S', 'W2W') for m in ('H', 'acc_known', 'rec_unknown'))
L += [f'W2 类的 H、已知准确率、未知召回与 F0 逐运行相同：{hid}', '']
# weight reliability
L += ['## 软权重可靠性（诊断）', '', '| 数据集 | 种子间 Spearman | 方向间 Spearman | 种子间 |Δw| 中位 / 95 分位 | 时域 | 频谱 | 包络 | 其他 | IQR=0 特征数 | 其中 w>0.5 | 有已知类被跳过的运行数 | s 全为 0 的运行数 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
pair = lambda u: u.replace('100to50', 'X').replace('100to75', '100to50').replace('X', '100to75') if u.startswith('100to') else \
    {'2000to1000': '2000to3000', '2000to3000': '2000to1000', 'g3000to1000': 'g3000to2000', 'g3000to2000': 'g3000to1000',
     'h40to20': 'h40to70', 'h40to70': 'h40to20'}.get(u.split('_')[0], None)
for g, us in groups.items():
    if g == 'all': continue
    sp, dw, dirc, T = [], [], [], collections.defaultdict(list)
    n0, n0t, sk, zero = [], [], 0, 0
    for u in us:
        S = [np.array(RUN[u][s]['diag']['s']) for s in range(3)]; W = [np.array(RUN[u][s]['diag']['w']) for s in range(3)]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            sp.append(spearmanr(S[a], S[b]).correlation if S[a].std() > 0 and S[b].std() > 0 else np.nan); dw.extend(np.abs(W[a] - W[b]))
        ty = np.array(RUN[u][0]['diag']['types'])
        for t in ('time', 'spectrum', 'envelope', 'other'):
            if (ty == t).any(): T[t].append(np.mean([W[s][ty == t].mean() for s in range(3)]))
        for s in range(3):
            dg = RUN[u][s]['diag']; n0.append(dg['n_iqr0']); n0t.append(dg['n_iqr0_in_top_half']); sk += len(dg['skipped_classes']) > 0; zero += np.std(dg['s']) == 0
        p = pair(u)
        if p and not p.startswith('100to') : p = p + '_' + u.split('_', 1)[1]
        if p in RUN and u < p:
            A_, B_ = np.mean(S, 0), np.mean([RUN[p][s]['diag']['s'] for s in range(3)], 0)
            if A_.std() > 0 and B_.std() > 0: dirc.append(spearmanr(A_, B_).correlation)
    tt = ' | '.join(f'{np.mean(T[t]):.2f}' if T[t] else '—' for t in ('time', 'spectrum', 'envelope', 'other'))
    L.append(f'| {g} | {np.nanmean(sp):.2f} | {f"{np.mean(dirc):.2f}（{len(dirc)} 对）" if dirc else "—"} | {np.median(dw):.3f} / {np.percentile(dw, 95):.3f} | {tt} | {np.mean(n0):.1f} | {np.mean(n0t):.1f} | {sk} | {zero} |')
L += ['', '注：s 全为 0 时（两个已知类都缺少高置信伪标签），w 退化为按特征序号排列；这些运行按登记保留，Spearman 计算时剔除。p1 的同一批运行也有此情况。']
open('summary_p2.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
