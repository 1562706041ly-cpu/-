"""N1 summary per register-n1 section 8. Usage: python sum_n1.py <runs dir> <base_n1.json> <out.md>"""
import json, glob, sys, collections, numpy as np
runs, base, outp = sys.argv[1:4]
B = json.load(open(base)); units = sorted(B)
R = collections.defaultdict(dict)
for f in glob.glob(f'{runs}/*.json'):
    r = json.load(open(f)); R[(r['unit'], r['seed'])][r['arm']] = r
ds = lambda u: 'pump' if u.startswith('100to') else 'motor' if u.startswith('2000') else 'gearM' if u.startswith('g3000') else 'HUST'
def val(u, s, arm, m):
    if arm in ('F0', 'N1A'): v = B[u][str(s)][arm]
    else:
        r = R.get((u, s), {}).get(arm[-1]); v = None if r is None else r['eval']
    if v is None: return np.nan
    x = v
    for k in m.split('.'): x = x.get(k) if isinstance(x, dict) else None
    return np.nan if x is None else float(x)
def paired(us, a, b, m):
    o = []
    for u in us:
        x = [val(u, s, a, m) - val(u, s, b, m) for s in range(3)]; x = [v for v in x if not np.isnan(v)]
        if x: o.append(np.mean(x))
    return np.array(o)
def um(us, a, m):
    o = []
    for u in us:
        x = [val(u, s, a, m) for s in range(3)]; x = [v for v in x if not np.isnan(v)]
        if x: o.append(np.mean(x))
    return np.array(o)
def boot(x):
    rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
fmt = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
done = sum(len(v) for v in R.values())
L = [f'# N1 汇总（完成作业 {done}/288）', '']
# decision identity
bad = [(u, s, a) for (u, s), v in R.items() for a, r in v.items() for m in ('H', 'acc_known', 'rec_unknown')
       if abs(r['eval'][m] - B[u][str(s)]['F0'][m]) > 1e-12]
L += [f'规则 5（H、已知准确率、未知召回与 F0 逐运行相同）：{"满足" if not bad else "不满足 " + str(bad[:5])}', '']
G = {'all': units}; [G.setdefault(ds(u), []).append(u) for u in units]
ARMS = ('F0', 'N1A', 'N1B', 'N1C')
for g, us in G.items():
    L += [f'## {g}（{len(us)} 个单元）', '', '| 指标 | ' + ' | '.join(ARMS) + ' |', '|---' * 5 + '|']
    for m in ('clu_cond', 'acc_unknown_clu', 'ari', 'nmi', 'kerr', 'auroc_cross', 'scale.med_same', 'scale.med_diff', 'scale.frac_same_lt1', 'scale.frac_diff_lt1'):
        L.append(f'| {m} | ' + ' | '.join(f'{np.nanmean(um(us, a, m)):.3f}' if len(um(us, a, m)) else '—' for a in ARMS) + ' |')
    over = {a: np.mean([val(u, s, a, 'n_unk') > 3 for u in us for s in range(3) if not np.isnan(val(u, s, a, 'n_unk'))]) for a in ARMS}
    under = {a: np.mean([val(u, s, a, 'n_unk') < 3 for u in us for s in range(3) if not np.isnan(val(u, s, a, 'n_unk'))]) for a in ARMS}
    L.append('| 高估率 K̂>3 | ' + ' | '.join(f'{over[a]:.3f}' for a in ARMS) + ' |')
    L.append('| 低估率 K̂<3 | ' + ' | '.join(f'{under[a]:.3f}' for a in ARMS) + ' |')
    L += ['', f'- A_cond: C−F0 {fmt(boot(paired(us, "N1C", "F0", "clu_cond")))}；C−A {fmt(boot(paired(us, "N1C", "N1A", "clu_cond")))}；'
          f'C−B {fmt(boot(paired(us, "N1C", "N1B", "clu_cond")))}；B−F0 {fmt(boot(paired(us, "N1B", "F0", "clu_cond")))}；B−A {fmt(boot(paired(us, "N1B", "N1A", "clu_cond")))}', '']
us = units
r1, r2, r3 = (boot(paired(us, 'N1C', b, 'clu_cond')) for b in ('F0', 'N1A', 'N1B'))
per = {g: paired(G[g], 'N1C', 'F0', 'clu_cond').mean() for g in ('pump', 'motor', 'gearM', 'HUST')}
dA = paired(us, 'N1C', 'F0', 'ari').mean(); dK = paired(us, 'N1C', 'F0', 'kerr').mean()
ok = [r1[1] > 0, r2[1] > 0, r3[1] > 0, all(v >= -0.01 for v in per.values()), not bad, dA >= -0.01 and dK <= 0.25]
L += ['## 入选判定（48 个单元）', '',
      f'1. C−F0 下限 > 0：{fmt(r1)} → {ok[0]}', f'2. C−N1A 下限 > 0：{fmt(r2)} → {ok[1]}', f'3. C−B 下限 > 0：{fmt(r3)} → {ok[2]}',
      f'4. 各数据集 C−F0 ≥ −0.01：' + '，'.join(f'{k} {v:+.3f}' for k, v in per.items()) + f' → {ok[3]}',
      f'5. 判定恒等 → {ok[4]}', f'6. ΔARI {dA:+.3f}（≥ −0.01），Δ|K̂−3| {dK:+.3f}（≤ 0.25） → {ok[5]}', '',
      f'**PG-RCL 入选：{"是" if all(ok) else "否"}**', '']
# training mechanism
def mech(arm):
    rs = [v[arm] for v in R.values() if arm in v]
    if not rs: return None
    dg = [d for r in rs for d in r['diag']]
    f = lambda k: [d[k] for d in dg if d[k] is not None]
    return dict(n=len(rs), lam=np.median([r['lam_used'] for r in rs]), lam_raw=np.median([r['lam_cal']['lam_raw'] for r in rs if r['lam_cal']['lam_raw'] is not None] or [np.nan]),
                clipped=sum(r['lam_cal']['lam_raw'] is not None and not (0.1 <= r['lam_cal']['lam_raw'] <= 100) for r in rs),
                cos=np.median(f('cos')) if f('cos') else np.nan, R=np.median(f('R_grad')) if f('R_grad') else np.nan,
                phys0=sum(r['phys_nonzero_steps'] == 0 for r in rs), uniq=np.mean([r['uniq_frac_mean'] for r in rs]),
                anchors=np.mean(f('n_anchor_valid')), sec=np.median([r['seconds'] for r in rs]))
L += ['## 训练机制', '', '| 方法 | 作业数 | λ 中位（截断前） | 被截断 | 梯度余弦中位 | R_grad 中位 | L_phys 全程为 0 | 唯一窗口比例 | 有效锚点/步 | 每作业秒数中位 |', '|---|---|---|---|---|---|---|---|---|---|']
for arm in ('B', 'C'):
    m = mech(arm)
    if m: L.append(f'| N1-{arm} | {m["n"]} | {m["lam"]:.3g}（{m["lam_raw"]:.3g}） | {m["clipped"]} | {m["cos"]:.3f} | {m["R"]:.3f} | {m["phys0"]} | {m["uniq"]:.3f} | {m["anchors"]:.1f} | {m["sec"]:.0f} |')
L += ['', '事先写定的解读：C−B 区间上限 < 0 才说明物理关系蒸馏降低了性能；区间含 0 只说明未发现明确差异。']
open(outp, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L[:4]))
