import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
import sys; sys.path.insert(0, '/projects/sandbox/v34-cs')
from sklearn.metrics import roc_auc_score
fp = '/projects/sandbox/.work/fonts/NotoSerifSC.ttf'; fm.fontManager.addfont(fp)
plt.rcParams.update({'font.family': ['STIXGeneral', fm.FontProperties(fname=fp).get_name()], 'font.size': 10.5, 'savefig.dpi': 300,
                     'axes.unicode_minus': False, 'xtick.direction': 'in', 'ytick.direction': 'in'})
import v34
D = json.load(open('score_hist.json'))
fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0))
for row, sp in enumerate(('C1_folda', 'C3_foldb')):
    d = D[sp]; isk = np.array(d['isk'])
    for col, (k, name, lg) in enumerate((('ova', 'OVANet：OVA 未知概率', False), ('maha', '马氏距离（log）', True))):
        ax = axes[row, col]; s = np.array(d[k], float); x = np.log(s) if lg else s
        bins = np.linspace(x.min(), x.max(), 40)
        ax.hist(x[isk], bins, color='#2e86c1', alpha=0.65, label='真实已知类')
        ax.hist(x[~isk], bins, color='#c0392b', alpha=0.55, label='真实未知类')
        t, _, _ = v34.otsu_split(np.maximum(s, 1e-12)); tt = t if lg else np.exp(t)
        ax.axvline(tt, color='black', linestyle='--', linewidth=1.1, label='目标域 Otsu 阈值')
        src = np.log(d['maha_src95']) if k == 'maha' else 0.5
        ax.axvline(src, color='#7f8c8d', linestyle=':', linewidth=1.4, label='源域阈值（原规则）')
        auc = roc_auc_score(~isk, s)
        ax.set_title(f'({"abcd"[row * 2 + col]}) {name}，{sp.replace("_fold", "")}，AUROC = {auc:.2f}', fontsize=10)
        ax.set_ylabel('窗口数')
        if row == 0 and col == 1: ax.legend(frameon=False, fontsize=8)
fig.text(0.01, -0.02, '注：100 % → 75 % 转速，目标域 T_adapt，种子 0，同输入。马氏距离按对数画；其源域阈值为有标签源域第 95 百分位，'
         '远在目标样本左侧，所以原规则把全部样本判为未知。标签只用于作图。', fontsize=8)
fig.tight_layout()
for e in ('png', 'pdf', 'svg'):
    fig.savefig(f'/projects/sandbox/analysis-cp/out/fig14_未知分数分布.{e}', bbox_inches='tight')
