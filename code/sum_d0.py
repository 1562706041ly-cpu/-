"""N8-C1-D0 summary + registered decision rules. Usage: python sum_d0.py <d0_eval.json> <d0_dist.json> <out.md>"""
import json, sys, collections, numpy as np
ev = json.load(open(sys.argv[1])); dist = {(r['unit'], r['seed']): r for r in json.load(open(sys.argv[2]))}
DEV = lambda u: 'pump' if u.startswith('100to') else 'motor' if u.startswith('2000') else 'gearM' if u.startswith('g3000') else 'HUST'
DIR = lambda u: u.split('_')[0]
nan = lambda x: np.nan if x is None else float(x)
U = collections.defaultdict(lambda: collections.defaultdict(list))
for r in ev:
    for sp, v in r['spaces'].items():
        for m in ('identity_acc', 'match_auroc', 'unk_auroc', 'shift'): U[(r['unit'], sp)][m].append(nan(v[m]))
units = sorted({r['unit'] for r in ev})
def um(us, sp, m):
    x = [np.nanmean(U[(u, sp)][m]) for u in us if not np.all(np.isnan(U[(u, sp)][m]))]; return np.array(x)
def paired(us, a, b, m):
    o = []
    for u in us:
        d = [x - y for x, y in zip(U[(u, a)][m], U[(u, b)][m]) if not (np.isnan(x) or np.isnan(y))]
        if d: o.append(np.mean(d))
    return np.array(o)
def boot(x):
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
f = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
M = ('identity_acc', 'match_auroc', 'unk_auroc', 'shift')
G = {'all': units}
for u in units: G.setdefault(DEV(u), []).append(u); G.setdefault(DIR(u), []).append(u)
L = ['# N8-C1-D0 汇总（单元 = 种子均值；配对自助 10000 次，default_rng(0)）', '']
for g, us in G.items():
    L += [f'## {g}（{len(us)} 个单元）', '', '| 指标 | 人工 | 未训练双谱 OE | CNN | CNN − 人工 [95%] | 有效单元 |', '|---|---|---|---|---|---|']
    for m in M:
        L.append(f'| {m} | ' + ' | '.join(f'{np.nanmean(um(us, sp, m)):.3f}' for sp in ('hand', 'OE', 'CNN')) + f' | {f(boot(paired(us, "CNN", "hand", m)))} | {len(paired(us, "CNN", "hand", m))} |')
    rs = [r for r in ev if r['unit'] in us]
    L += ['', f'- 分歧（无标签）：最近已知类不同的簇 {sum(dist[(r["unit"], r["seed"])]["disagree_nearest"] for r in rs)}，未知排序集合差异 {sum(dist[(r["unit"], r["seed"])]["disagree_rank"] for r in rs)}，两者并集（去重）{sum(dist[(r["unit"], r["seed"])]["disagree_union"] for r in rs)}；'
          f'互补（事后）：CNN 对人工错 {sum(r["complement"]["cnn_right_hand_wrong"] for r in rs)}，人工对 CNN 错 {sum(r["complement"]["hand_right_cnn_wrong"] for r in rs)}', '']
# per known class
L += ['## 按已知类的身份准确率（人工 / CNN）', '']
for g in ('pump', 'motor', 'gearM', 'HUST'):
    pc = collections.defaultdict(lambda: {'hand': [], 'CNN': []})
    for r in ev:
        if DEV(r['unit']) != g: continue
        for sp in ('hand', 'CNN'):
            for c, v in r['spaces'][sp]['identity_per_class'].items():
                if v is not None: pc[c][sp].append(v)
    L.append(f'- {g}: ' + '；'.join(f'类 {c}: {np.mean(v["hand"]):.3f} / {np.mean(v["CNN"]):.3f}（n={len(v["hand"])}）' for c, v in sorted(pc.items())))
# decision rules
L += ['', '## 登记的决策规则', '']
inc = {m: boot(paired(units, 'CNN', 'hand', m)) for m in ('identity_acc', 'match_auroc', 'unk_auroc')}
r1 = all(inc[m][1] <= 0 for m in inc)
L.append(f'1. 全部单元 CNN − 人工：身份 {f(inc["identity_acc"])}，匹配 AUROC {f(inc["match_auroc"])}，未知排序 AUROC {f(inc["unk_auroc"])} → '
         + ('**三项下限都 ≤ 0：无增量，停止当前深度距离门控路线**' if r1 else '至少一项下限 > 0'))
for g in ('pump', 'motor', 'gearM', 'HUST'):
    us = G[g]; rs = [r for r in ev if r['unit'] in us]
    d = {m: boot(paired(us, 'CNN', 'hand', m)) for m in ('identity_acc', 'match_auroc', 'unk_auroc')}
    part = [m for m in d if d[m][0] >= 0.02 and d[m][1] > 0]
    harm = d['identity_acc'][0] <= -0.05
    ceil = [m for m in ('identity_acc', 'match_auroc', 'unk_auroc') if np.nanmean(um(us, 'hand', m)) >= 0.99 and np.nanmean(um(us, 'CNN', m)) >= 0.99]
    nd = sum(dist[(r['unit'], r['seed'])]['disagree_union'] for r in rs)       # distinct clusters (union), registered
    L.append(f'- {g}: 规则 2 有增量的指标 {part or "无"}；规则 3 破坏身份（Δ ≤ −0.05）{harm}（Δ {d["identity_acc"][0]:+.3f}）；'
             f'规则 4 天花板 {ceil or "无"}；规则 5 分歧簇 {nd}（< 20 → 检验效力不足）{nd < 20}')
open(sys.argv[3], 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('summary lines', len(L))
