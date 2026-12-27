import json, glob, collections, numpy as np
DS = [('100to', 'pump'), ('2000to', 'motor'), ('g3000', 'gearM'), ('h40', 'HUST'), ('mcc5H', 'gearH')]
ds = lambda u: next(n for p, n in DS if u.startswith(p))
RUN = collections.defaultdict(dict)
for f in glob.glob('runs/*.json'):
    d = json.load(open(f)); RUN[d['unit']][d['seed']] = d
units = sorted(RUN); assert len(units) == 54 and all(len(RUN[u]) == 3 for u in units)
nan = lambda x: np.nan if x is None else float(x)
def boot(x, lv=0.05):
    x = np.asarray(x, float); rng = np.random.default_rng(0); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 100 * lv / 2), np.percentile(b, 100 * (1 - lv / 2))
fmt = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
fm0 = lambda r: f'{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]'
def A_val(u, s, arm, m):
    d = RUN[u][s]; return nan(d['F0'][m]) if arm == 'F0' else nan(d['A'][arm][m])
def paired(us, a, b, m):
    out = []
    for u in us:
        x = [A_val(u, s, a, m) - A_val(u, s, b, m) for s in range(3)]; x = [v for v in x if not np.isnan(v)]
        if x: out.append(np.mean(x))
    return np.array(out)
def um(us, f):
    out = []
    for u in us:
        x = [nan(f(RUN[u][s])) for s in range(3)]; x = [v for v in x if not np.isnan(v)]
        if x: out.append(np.mean(x))
    return np.array(out)
L = ['# p3 汇总（register-p3 @ 6d20d4d；单元 = 有效种子均值；单元级自助 10000 次，default_rng(0)）', '']
Aunits = [u for u in units if not u.startswith('mcc5H')]
gA = {'all(48)': Aunits}; [gA.setdefault(ds(u), []).append(u) for u in Aunits]
L += ['## A. 谱视图作为合并空间（W2 隔离，H 与 F0 逐运行相同）', '']
for g, us in gA.items():
    L += [f'### {g}', '', '| 指标 | F0 | M-OS | M-EOS | M-OE | M-HOE |', '|---|---|---|---|---|---|']
    for m in ('clu_cond', 'acc_unknown_clu', 'ari', 'nmi', 'kerr'):
        L.append(f'| {m} | ' + ' | '.join(f'{np.mean(um(us, lambda d, a=a: d["F0"][m] if a == "F0" else d["A"][a][m])):.3f}' for a in ('F0', 'OS', 'EOS', 'OE', 'HOE')) + ' |')
    r1, r2, r3 = boot(paired(us, 'OE', 'OS', 'clu_cond')), boot(paired(us, 'OE', 'EOS', 'clu_cond')), boot(paired(us, 'OE', 'F0', 'clu_cond'))
    ari = {a: np.mean(um(us, lambda d, a=a: d['A'][a]['ari'])) for a in ('OS', 'EOS', 'OE')}
    comp = r1[1] > 0 and r2[1] > 0 and ari['OE'] >= min(ari['OS'], ari['EOS']) - 0.01
    L += ['', f'- A_cond(OE − OS) = {fmt(r1)}；A_cond(OE − EOS) = {fmt(r2)}；ARI(OE) {ari["OE"]:.3f} vs min(OS, EOS) {min(ari["OS"], ari["EOS"]):.3f} → 互补性成立：**{"是" if comp else "否"}**',
          f'- A_cond(OE − F0) = {fmt(r3)} → 谱视图可用于未知发现：**{"是" if r3[1] > 0 else "否"}**',
          f'- 其他：OS − F0 = {fmt(boot(paired(us, "OS", "F0", "clu_cond")))}；EOS − F0 = {fmt(boot(paired(us, "EOS", "F0", "clu_cond")))}；HOE − F0 = {fmt(boot(paired(us, "HOE", "F0", "clu_cond")))}（探索性）', '']
L += ['### A3 跨视图诊断（F0 拒识的全部 T_adapt 样本，k = 10）', '',
      '| 数据集 | 纯度 人工/OS/EOS | 纯度（锚点真实未知）人工/OS/EOS | 投票准确率 人工/OS/EOS | Jaccard | OS错EOS对 | EOS错OS对 | 都对 | 都错 | 共同近邻覆盖/纯度 | 跨组共同近邻 比例/纯度 | 跨组基准率 |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|']
for g, us in gA.items():
    q = lambda k: np.nanmean(um(us, lambda d: d['A']['diag'][k] if d['A']['diag'] else None))
    L.append(f'| {g} | {q("pur_hand"):.3f}/{q("pur_OS"):.3f}/{q("pur_EOS"):.3f} | {q("pur_hand_unk"):.3f}/{q("pur_OS_unk"):.3f}/{q("pur_EOS_unk"):.3f} | '
             f'{q("acc_hand"):.3f}/{q("acc_OS"):.3f}/{q("acc_EOS"):.3f} | {q("jaccard"):.3f} | {q("os_wrong_eos_right"):.3f} | {q("eos_wrong_os_right"):.3f} | '
             f'{q("both_right"):.3f} | {q("both_wrong"):.3f} | {q("joint_cov"):.3f}/{q("joint_pur"):.3f} | {q("joint_cross_frac"):.3f}/{q("joint_cross_pur"):.3f} | {q("cross_base"):.3f} |')
L += ['', '只含真实未知样本的版本（诊断）：', '', '| 数据集 | 纯度 人工/OS/EOS | Jaccard | OS错EOS对 | EOS错OS对 | 共同近邻纯度 |', '|---|---|---|---|---|---|']
for g, us in gA.items():
    q = lambda k: np.nanmean(um(us, lambda d: d['A']['diag_unk_only'][k] if d['A']['diag_unk_only'] else None))
    L.append(f'| {g} | {q("pur_hand"):.3f}/{q("pur_OS"):.3f}/{q("pur_EOS"):.3f} | {q("jaccard"):.3f} | {q("os_wrong_eos_right"):.3f} | {q("eos_wrong_os_right"):.3f} | {q("joint_pur"):.3f} |')
# ---- B
L += ['', '## B. 人工特征跨组关系（54 个单元，k = 10 判定）', '']
gB = {'all(54)': units}; [gB.setdefault(ds(u), []).append(u) for u in units]
L += ['| 数据集 | P_cross [95%] | B_cross | ΔP [95%] | 提升 | 覆盖率 | 误连率 | 覆盖率/误连率（纯度≥0.8） | AUROC [95%] | 组内边精度（参考） | 组数/并列 | 有效单元 ΔP/覆盖/AUROC |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
res = {}
for g, us in gB.items():
    v = lambda k, kk='k10': um(us, lambda d: d['B'][kk][k] if d['B'][kk] else None)
    P, B, dP, AU = v('P_cross'), v('B_cross'), v('dP'), v('auroc')
    cov, fl = v('cover'), v('falselink')
    res[g] = dict(P=P.mean(), dP=boot(dP), cov=cov.mean() if len(cov) else np.nan, fl=fl.mean() if len(fl) else np.nan, AU=boot(AU), dPm=dP.mean())
    L.append(f'| {g} | {fm0(boot(P))} | {B.mean():.3f} | {fmt(boot(dP))} | {np.nanmean(v("lift")):.2f} | {res[g]["cov"]:.3f} | {res[g]["fl"]:.3f} | '
             f'{np.nanmean(v("cover_pur08")):.3f}/{np.nanmean(v("falselink_pur08")):.3f} | {fm0(boot(AU))} | {np.nanmean(v("P_within")):.3f} | '
             f'{np.mean(v("n_groups")):.1f}/{np.mean(v("n_groups_tie")):.1f} | {len(dP)}/{len(cov)}/{len(AU)} |')
a = res['all(54)']; dsn = [g for g in gB if g != 'all(54)']
hard = a['P'] >= 0.80 and a['dP'][1] > 0 and a['cov'] >= 0.20 and a['fl'] < a['cov'] and sum(res[g]['dPm'] > 0 for g in dsn) >= 4
soft = a['AU'][1] > 0.5 and sum(res[g]['AU'][0] > 0.6 for g in dsn) >= 4
L += ['', f'- 硬边监督：P_cross {a["P"]:.3f}（≥0.80？{a["P"] >= 0.8}）；ΔP 下限 {a["dP"][1]:+.3f}（>0？{a["dP"][1] > 0}）；覆盖率 {a["cov"]:.3f}（≥0.20？{a["cov"] >= 0.2}）；误连率 {a["fl"]:.3f} < 覆盖率？{a["fl"] < a["cov"]}；平均 ΔP > 0 的数据集 {sum(res[g]["dPm"] > 0 for g in dsn)}/5 → **{"支持" if hard else "不支持"}**',
      f'- 软约束：AUROC 下限 {a["AU"][1]:.3f}（>0.5？{a["AU"][1] > 0.5}）；AUROC > 0.6 的数据集 {sum(res[g]["AU"][0] > 0.6 for g in dsn)}/5 → **{"支持" if soft else "不支持"}**',
      '', 'k = 5 / 20（只报告）：']
for kk in ('k5', 'k20'):
    v = lambda k: um(units, lambda d: d['B'][kk][k] if d['B'][kk] else None)
    L.append(f'- {kk}: P_cross {np.mean(v("P_cross")):.3f}，ΔP {fmt(boot(v("dP")))}，覆盖率 {np.mean(v("cover")):.3f}，误连率 {np.mean(v("falselink")):.3f}')
open('summary_p3.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
