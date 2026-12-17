"""Comparison figures for the centrifugal-pump experiments (thesis style). Input: runs_metrics.csv (collect_data.py) and
the registered comparison files. Output: fig*.png (300 dpi), fig*.pdf, fig*.svg in ./out.
Fonts: Chinese = FONT_CN (default Noto Serif SC, close to 宋体), Latin / digits = STIX (close to Times New Roman).
To use 宋体 locally on Windows: python make_figs.py --cn "C:/Windows/Fonts/simsun.ttc"
"""
import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager as fm             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--cn', default='/projects/sandbox/.work/fonts/NotoSerifSC.ttf')
ap.add_argument('--root', default='/projects/sandbox')
a = ap.parse_args()
fm.fontManager.addfont(a.cn)
CN = fm.FontProperties(fname=a.cn).get_name()
plt.rcParams.update({'font.family': ['STIXGeneral', CN], 'mathtext.fontset': 'stix', 'font.size': 10.5,
                     'axes.unicode_minus': False, 'axes.linewidth': 0.8, 'savefig.dpi': 300,
                     'xtick.direction': 'in', 'ytick.direction': 'in'})
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

NAME = {'v2': '本文方法', 'v1': '本文方法\n（仅簇级判定）', 'v3': '本文方法\n+伪标签纠正', 'OSBP': 'OSBP',
        'DANN': 'DANN+阈值', 'DCC': 'DCC', 'PLA-CLM': 'PLA-CLM', 'OVANet': 'OVANet', 'MFCL': 'MFCL', "E0'": "E0′"}
NAME1 = {k: v.replace('\n', '') for k, v in NAME.items()}
ORDER = {'50': ['v2', 'v1', 'v3', 'PLA-CLM', 'OVANet', 'DCC', 'MFCL', 'DANN', 'OSBP', "E0'"],
         '75': ['v2', 'v1', 'v3', 'OVANet', 'PLA-CLM', 'DCC']}
OURS = {'v2': '#c0392b', 'v1': '#e67e22', 'v3': '#f1c40f'}
BASEC = '#7f8c8d'
TASK = {'50': '100 % → 50 % 转速', '75': '100 % → 75 % 转速'}
METRIC = {'acc_known': '已知类准确率', 'rec_unknown': '未知召回率', 'H': 'H 分数', 'acc_unknown_clu': '未知聚类准确率',
          'nmi': 'NMI'}

R = list(csv.DictReader(open(os.path.join(HERE, 'runs_metrics.csv'), encoding='utf-8')))
for r in R:
    for k in METRIC:
        r[k] = float(r[k])


def vals(task, m, k):
    return np.array([r[k] for r in R if r['task'] == task and r['method'] == m], float)


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1: grouped bars H + unknown clustering accuracy
def fig1():
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.4))
    for ax, task, tag in zip(axes, ('50', '75'), ('(a)', '(b)')):
        ms = ORDER[task]
        x = np.arange(len(ms))
        w = 0.38
        for j, (k, hatch) in enumerate((('H', ''), ('acc_unknown_clu', '///'))):
            mu = [np.nanmean(vals(task, m, k)) for m in ms]
            sd = [np.nanstd(vals(task, m, k)) for m in ms]
            col = [OURS.get(m, BASEC) for m in ms]
            b = ax.bar(x + (j - 0.5) * w, mu, w, yerr=sd, color=col, edgecolor='black', linewidth=0.6, hatch=hatch,
                       error_kw=dict(elinewidth=0.7, capsize=2), alpha=1.0 if j == 0 else 0.55)
            if k == 'H':
                for xi, v, e in zip(x, mu, sd):
                    ax.text(xi - 0.5 * w, min(v + e, 1.0) + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([NAME1[m] for m in ms], fontsize=8, rotation=25, ha='right', rotation_mode='anchor')
        ax.set_ylim(0, 1.12)
        ax.set_ylabel('分数')
        ax.set_title(f'{tag} {TASK[task]}', fontsize=10.5)
        ax.grid(axis='y', linestyle=':', linewidth=0.5)
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor='white', edgecolor='black', label='H 分数'),
                            Patch(facecolor='white', edgecolor='black', hatch='///', label='未知聚类准确率')],
                   loc='upper right', frameon=False, fontsize=9)
    fig.text(0.01, -0.01, '注：柱高为 18 个运行（6 个划分 × 3 个种子）的均值，误差线为标准差；彩色为本文方法，灰色为对比方法。',
             fontsize=8)
    fig.tight_layout()
    save(fig, 'fig1_对比_H与未知聚类准确率')


# ------------------------------------------------------------------ Fig. 2: radar of 5 metrics
def fig2():
    ks = list(METRIC)
    ang = np.linspace(0, 2 * np.pi, len(ks), endpoint=False).tolist()
    ang += ang[:1]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), subplot_kw=dict(polar=True))
    styles = {'v2': ('-', 1.8), 'v1': ('--', 1.3), 'v3': (':', 1.3)}
    bcol = ['#34495e', '#16a085', '#8e44ad', '#2980b9', '#7f8c8d', '#95a5a6', '#bdc3c7']
    for ax, task, tag in zip(axes, ('50', '75'), ('(a)', '(b)')):
        bi = 0
        ms = [m for m in ORDER[task] if m not in ("E0'",)]
        for m in ms:
            v = [np.nanmean(vals(task, m, k)) for k in ks]
            v += v[:1]
            if m in OURS:
                ls, lw = styles[m]
                ax.plot(ang, v, ls, color=OURS[m], linewidth=lw, label=NAME1[m])
                if m == 'v2':
                    ax.fill(ang, v, color=OURS[m], alpha=0.12)
            else:
                ax.plot(ang, v, '-', color=bcol[bi % len(bcol)], linewidth=0.9, marker='o', markersize=2.5, label=NAME1[m])
                bi += 1
        ax.set_xticks(ang[:-1])
        ax.set_xticklabels([METRIC[k] for k in ks], fontsize=8.5)
        ax.tick_params(axis='x', pad=16)
        ax.set_rlabel_position(54)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=7)
        ax.set_title(f'{tag} {TASK[task]}', fontsize=10.5, pad=14)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=7.5)
    fig.text(0.01, -0.06, '注：各指标为 18 个运行的均值；E0′ 几乎全部判为未知（H = 0.006），未画出。', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig2_雷达图_五项指标')


# ------------------------------------------------------------------ Fig. 3: per-split H heatmap
def fig3():
    spl = ['C1_folda', 'C1_foldb', 'C2_folda', 'C2_foldb', 'C3_folda', 'C3_foldb']
    lab = ['C1a', 'C1b', 'C2a', 'C2b', 'C3a', 'C3b']
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.75))
    for ax, task, tag in zip(axes, ('50', '75'), ('(a)', '(b)')):
        ms = ORDER[task]
        Mx = np.array([[np.mean([r['H'] for r in R if r['task'] == task and r['method'] == m and r['split'] == sp])
                        for sp in spl] for m in ms])
        im = ax.imshow(Mx, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
        for i in range(Mx.shape[0]):
            for j in range(Mx.shape[1]):
                ax.text(j, i, f'{Mx[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                        color='white' if Mx[i, j] > 0.65 else 'black')
        ax.set_xticks(range(len(spl)))
        ax.set_xticklabels(lab, fontsize=8.5)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels([NAME1[m] for m in ms], fontsize=8)
        ax.set_xlabel('划分')
        ax.set_title(f'{tag} {TASK[task]}', fontsize=10.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label('H 分数')
    fig.text(0.01, -0.02, '注：每格为该划分 3 个种子的 H 均值。', fontsize=8)
    save(fig, 'fig3_热力图_各划分H')


# ------------------------------------------------------------------ Fig. 4: forest plot of registered paired differences
def fig4():
    c2 = json.load(open(f'{a.root}/cmp-cs-v2/compare_cmp_v2.json'))['comparisons']
    c1 = json.load(open(f'{a.root}/cmp-cs-v1/compare_cmp_v1.json'))['comparisons']
    c7 = json.load(open(f'{a.root}/cmp75-eval/summary_cmp75.json'))['comparisons']
    B = {'osbp': 'OSBP', 'dann': 'DANN+阈值', 'dcc': 'DCC', 'placlm': 'PLA-CLM'}
    rows = {'H': [], 'acc_unknown_clu': []}
    for k in ('H', 'acc_unknown_clu'):
        for m in ('v1', 'v2'):
            for b, bn in B.items():
                c = c2[f'{m}-{b}'][k]
                rows[k].append(('50', f'{NAME1[m]} − {bn}', c['mean'], c['lo'], c['hi']))
        for b, bn in (('ovanet', 'OVANet'), ('mfcl', 'MFCL'), ('e0p', 'E0′')):
            c = c1[b][k]
            rows[k].append(('50', f'{NAME1["v1"]} − {bn}', c['mean'], c['lo'], c['hi']))
        for m in ('v1', 'v2', 'v3'):
            for bn in ('OVANet', 'DCC', 'PLA-CLM'):
                c = c7[f'{m} - {bn} | {k}']
                rows[k].append(('75', f'{NAME1[m]} − {bn}', c['mean'], c['lo'], c['hi']))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 7.4), sharey=True)
    for ax, k, tag in zip(axes, ('H', 'acc_unknown_clu'), ('(a)', '(b)')):
        rr = rows[k]
        y = np.arange(len(rr))[::-1]
        for yi, (task, lab, mu, lo, hi) in zip(y, rr):
            col = '#c0392b' if lo > 0 else ('#2980b9' if hi < 0 else '#7f8c8d')
            mk = 'o' if task == '50' else 's'
            ax.errorbar(mu, yi, xerr=[[mu - lo], [hi - mu]], fmt=mk, color=col, markersize=4, elinewidth=1, capsize=2)
        ax.axvline(0, color='black', linewidth=0.8)
        n50 = sum(1 for r in rr if r[0] == '50')
        ax.axhline(y[n50 - 1] - 0.5, color='black', linewidth=0.5, linestyle='--')
        ax.set_yticks(y)
        ax.set_ylim(-0.8, len(rr) + 0.2)
        ax.set_yticklabels([r[1] for r in rr], fontsize=7.5)
        ax.set_xlabel(f'{METRIC[k]}差值（95 % 区间）')
        ax.set_title(f'{tag} {METRIC[k]}', fontsize=10.5)
        ax.grid(axis='x', linestyle=':', linewidth=0.5)
        ax.text(0.06, y[0] + 0.6, '50 % 转速', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8.5)
        ax.text(0.06, y[n50] + 0.3, '75 % 转速', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8.5)
    fig.text(0.01, -0.02, '注：圆点为 50 %、方块为 75 % 转速；红色 = 区间下限 > 0（优于），蓝色 = 上限 < 0（不如），灰色 = 未见差异。'
             '区间为划分级自助 95 %（6 个划分，10000 次）。', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig4_森林图_配对差值')


# ------------------------------------------------------------------ Fig. 5: ablations
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ax = axes[0]
    v = [0.0, np.mean(vals('50', 'v1', 'H'))]
    ax.bar([0, 1], v, 0.55, color=[BASEC, OURS['v1']], edgecolor='black', linewidth=0.6)
    for i, t in enumerate(v):
        ax.text(i, t + 0.02, f'{t:.3f}', ha='center', fontsize=8.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['源域阈值', '目标域 Otsu'])
    ax.set_ylim(0, 1); ax.set_ylabel('H 分数'); ax.set_title('(a) 判定阈值来源', fontsize=10.5)
    ax = axes[1]
    a0, a1 = vals('50', 'v1_noTA', 'H'), vals('50', 'v1', 'H')
    ax.bar([0, 1], [a0.mean(), a1.mean()], 0.55, yerr=[a0.std(), a1.std()], color=[BASEC, OURS['v1']], edgecolor='black',
           linewidth=0.6, error_kw=dict(elinewidth=0.7, capsize=2))
    for i, t in enumerate([a0.mean(), a1.mean()]):
        ax.text(i, t + 0.08, f'{t:.3f}', ha='center', fontsize=8.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['无按域对齐', '按域对齐'])
    ax.set_ylim(0, 1); ax.set_title('(b) 按域对齐', fontsize=10.5)
    ax = axes[2]
    Ks, H = [8, 10, 15, 20], [0.779, 0.879, 0.801, 0.756]
    ax.plot(Ks, H, 'o-', color=OURS['v1'], linewidth=1.3)
    for k, h in zip(Ks, H):
        ax.text(k, h + 0.035, f'{h:.3f}', ha='center', fontsize=8.5)
    ax.axhline(max(np.mean(vals('75', b, 'H')) for b in ('OVANet', 'DCC', 'PLA-CLM')), color=BASEC, linestyle='--',
               linewidth=0.9)
    ax.text(20, 0.23, '最好的对比方法', ha='right', fontsize=8, color='#555555')
    ax.set_xticks(Ks); ax.set_xlim(6.5, 21.5); ax.set_xlabel('簇数 K'); ax.set_ylim(0, 1); ax.set_title('(c) 簇数敏感性（75 % 转速）', fontsize=10.5)
    for ax in axes:
        ax.grid(axis='y', linestyle=':', linewidth=0.5); ax.set_axisbelow(True)
    fig.text(0.01, -0.06, '注：(a)(b) 为 100 % → 50 % 转速、仅簇级判定，(b) 为 18 个运行均值 ± 标准差；(c) 为 60 个运行均值（种子 0–9），'
             'K = 10 为本文取值。', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig5_消融')


# ------------------------------------------------------------------ Fig. 6: Paderborn (means only)
def fig6():
    ms = ['v2', 'v1', 'PLA-CLM', 'DCC', 'OVANet']
    H = {'v2': 0.353, 'v1': 0.313, 'PLA-CLM': 0.305, 'DCC': 0.254, 'OVANet': 0.015}
    C = {'v2': 0.191, 'v1': 0.176, 'PLA-CLM': 0.390, 'DCC': 0.286, 'OVANet': 0.032}
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(ms)); w = 0.38
    col = [OURS.get(m, BASEC) for m in ms]
    ax.bar(x - w / 2, [H[m] for m in ms], w, color=col, edgecolor='black', linewidth=0.6, label='H 分数')
    ax.bar(x + w / 2, [C[m] for m in ms], w, color=col, edgecolor='black', linewidth=0.6, hatch='///', alpha=0.55,
           label='未知聚类准确率')
    for xi, m in zip(x, ms):
        ax.text(xi - w / 2, H[m] + 0.01, f'{H[m]:.2f}', ha='center', fontsize=7.5)
        ax.text(xi + w / 2, C[m] + 0.01, f'{C[m]:.2f}', ha='center', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([NAME[m] for m in ms], fontsize=8.5)
    ax.set_ylim(0, 0.6); ax.set_ylabel('分数'); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title('Paderborn 轴承 1500 → 900 rpm', fontsize=10.5)
    ax.grid(axis='y', linestyle=':', linewidth=0.5); ax.set_axisbelow(True)
    fig.text(0.01, -0.06, '注：种子 0–2 均值（PLA-CLM 只有 4 个运行），没有逐运行文件，未画误差线。', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig6_Paderborn')


# ------------------------------------------------------------------ Fig. 7: baselines, signal input vs same (feature) input
def fig7():
    pairs = [('OVANet', 'OVANet(特征)'), ('DCC', 'DCC(特征)'), ('OSBP', 'OSBP(特征)'), ('DANN', 'DANN(特征)')]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, task, tag in zip(axes, ('50', '75'), ('(a)', '(b)')):
        labs, sig, fea = [], [], []
        for a, b in pairs:
            v1 = vals(task, a, 'H'); v2 = vals(task, b, 'H')
            labs.append(NAME1.get(a, a)); sig.append(np.mean(v1) if len(v1) else np.nan); fea.append(np.mean(v2))
        x = np.arange(len(labs)); w = 0.36
        ax.bar(x - w / 2, np.nan_to_num(sig), w, color=BASEC, edgecolor='black', linewidth=0.6, label='信号输入（对数谱 + 1-D CNN）')
        ax.bar(x + w / 2, fea, w, color='#bdc3c7', edgecolor='black', linewidth=0.6, hatch='...', label='与本文相同的特征输入')
        for xi, a_, b_ in zip(x, sig, fea):
            if np.isfinite(a_):
                ax.text(xi - w / 2, a_ + 0.015, f'{a_:.2f}', ha='center', fontsize=7.5)
            else:
                ax.text(xi - w / 2, 0.015, '未运行', ha='center', fontsize=7, rotation=90)
            ax.text(xi + w / 2, b_ + 0.015, f'{b_:.2f}', ha='center', fontsize=7.5)
        for m, ls in (('v1', '--'), ('v2', '-')):
            ax.axhline(np.mean(vals(task, m, 'H')), color=OURS[m], linestyle=ls, linewidth=1.3, label=NAME1[m])
        ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(0, 1); ax.set_title(f'{tag} {TASK[task]}', fontsize=10.5)
        ax.grid(axis='y', linestyle=':', linewidth=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('H 分数')
    axes[1].legend(loc='upper right', frameon=False, fontsize=7.5)
    fig.text(0.01, -0.04, '注：18 个运行均值；75 % 转速上 OSBP、DANN 未运行信号输入版本。横线为本文方法。', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig7_基线_信号输入与特征输入')


# ------------------------------------------------------------------ Fig. 8: forest plot vs same-input baselines
def fig8():
    S = json.load(open(f'{a.root}/cmp-feat/summary_feat.json', encoding='utf-8'))
    B = ['OSBP', 'DANN', 'DCC', 'OVANet', 'MSP', 'MAHA']
    BN = {'MSP': 'MSP 阈值', 'MAHA': '马氏距离阈值', 'DANN': 'DANN+阈值'}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 6.4), sharey=True)
    for ax, k, tag in zip(axes, ('H', 'acc_unknown_clu'), ('(a)', '(b)')):
        rr = []
        for task in ('50', '75'):
            for m in ('v1', 'v2', 'v3'):
                for b in B:
                    c = S[f'{task}|{m}-{b}(特征)|{k}']
                    rr.append((task, f'{NAME1[m]} − {BN.get(b, b)}', c['mean'], c['lo'], c['hi']))
        y = np.arange(len(rr))[::-1]
        for yi, (task, lab, mu, lo, hi) in zip(y, rr):
            col = '#c0392b' if lo > 0 else ('#2980b9' if hi < 0 else '#7f8c8d')
            ax.errorbar(mu, yi, xerr=[[mu - lo], [hi - mu]], fmt='o' if task == '50' else 's', color=col, markersize=3.5,
                        elinewidth=1, capsize=2)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.axhline(y[17] - 0.5, color='black', linewidth=0.5, linestyle='--')
        ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rr], fontsize=6.5); ax.set_ylim(-0.8, len(rr) + 0.6)
        ax.text(0.04, y[0] + 1.0, '50 % 转速', transform=ax.get_yaxis_transform(), fontsize=8.5)
        ax.text(0.04, y[18] + 0.9, '75 % 转速', transform=ax.get_yaxis_transform(), fontsize=8.5)
        ax.set_xlabel(f'{METRIC[k]}差值（95 % 区间）'); ax.set_title(f'{tag} {METRIC[k]}', fontsize=10.5)
        ax.grid(axis='x', linestyle=':', linewidth=0.5)
    fig.text(0.01, -0.03, '注：对比方法与本文方法使用相同的特征输入。红色 = 优于，蓝色 = 不如，灰色 = 未见差异。MSP、马氏距离阈值把全部目标样本'
             '判为未知（H ≈ 0），其未知聚类准确率因此偏高。', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'fig8_森林图_同输入基线')


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
    print(sorted(os.listdir(OUT)))
