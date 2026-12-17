import glob, json, csv, numpy as np
R = [json.load(open(p)) for p in glob.glob('runs/*.json')]
C = list(csv.DictReader(open('/projects/sandbox/fig-cmp/runs_metrics.csv', encoding='utf-8')))
rows = {}
clean = {'v1': 'v1', 'v2': 'v2', 'ovanet': 'OVANet(特征)', 'dcc': 'DCC(特征)'}
for m, n in clean.items():
    v = [r for r in C if r['task'] == '50' and r['method'] == n]
    rows[('clean', m)] = (np.mean([float(r['H']) for r in v]), np.nanmean([float(r['acc_unknown_clu']) for r in v]), len(v))
for s in (10.0, 6.0, 2.0, -2.0):
    for m in clean:
        v = [r[m] for r in R if r['snr'] == s]
        rows[(s, m)] = (np.mean([e['H'] for e in v]), np.nanmean([e['acc_unknown_clu'] for e in v]), len(v))
L = ['SNR     ' + ' '.join(f'{m:>16s}' for m in clean)]
for s in ('clean', 10.0, 6.0, 2.0, -2.0):
    L.append(f'{str(s):7s} ' + ' '.join(f'H {rows[(s, m)][0]:.3f} clu {rows[(s, m)][1]:.3f}' for m in clean))
open('summary_noise.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
json.dump({f'{k[0]}|{k[1]}': v for k, v in rows.items()}, open('summary_noise.json', 'w'), indent=1, default=float)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
fp = '/projects/sandbox/.work/fonts/NotoSerifSC.ttf'; fm.fontManager.addfont(fp)
plt.rcParams.update({'font.family': ['STIXGeneral', fm.FontProperties(fname=fp).get_name()], 'font.size': 10.5, 'savefig.dpi': 300,
                     'axes.unicode_minus': False, 'xtick.direction': 'in', 'ytick.direction': 'in'})
xs = ['无噪声', '10', '6', '2', '−2']; keys = ['clean', 10.0, 6.0, 2.0, -2.0]
sty = {'v2': ('本文方法', '#c0392b', 'o-'), 'v1': ('本文方法（仅簇级判定）', '#e67e22', 's--'),
       'ovanet': ('OVANet（同输入）', '#34495e', '^-'), 'dcc': ('DCC（同输入）', '#16a085', 'v-')}
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
for ax, j, lab in zip(axes, (0, 1), ('H 分数', '未知聚类准确率')):
    for m, (n, c, st) in sty.items():
        ax.plot(range(5), [rows[(k, m)][j] for k in keys], st, color=c, label=n, markersize=5, linewidth=1.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(xs); ax.set_xlabel('目标域信噪比 SNR / dB'); ax.set_ylabel(lab); ax.set_ylim(0, 1)
    ax.grid(linestyle=':', linewidth=0.5)
axes[0].legend(frameon=False, fontsize=8)
fig.text(0.01, -0.05, '注：100 % → 50 % 转速，只给目标域加高斯白噪声；6 个划分 × 种子 0–2 均值。', fontsize=8)
fig.tight_layout()
for e in ('png', 'pdf', 'svg'):
    fig.savefig(f'/projects/sandbox/analysis-cp/out/fig13_抗噪.{e}', bbox_inches='tight')
