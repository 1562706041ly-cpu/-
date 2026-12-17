"""Figures 9-12 (descriptive): cluster decision, role-level confusion, t-SNE, unknown-class count. Uses analysis.json,
one v2 run (100 -> 75, C1_folda, seed 0; frozen code) for t-SNE, and the uploaded OVANet predictions (75 %)."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/confirm75', '/projects/sandbox/feat-cs-v1', '/projects/sandbox/cmp75-eval',
          '/projects/sandbox/fig-cmp'):
    sys.path.insert(0, p)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib import font_manager as fm               # noqa: E402
fp = '/projects/sandbox/.work/fonts/NotoSerifSC.ttf'
fm.fontManager.addfont(fp)
plt.rcParams.update({'font.family': ['STIXGeneral', fm.FontProperties(fname=fp).get_name()], 'mathtext.fontset': 'stix',
                     'font.size': 10.5, 'axes.unicode_minus': False, 'savefig.dpi': 300, 'xtick.direction': 'in',
                     'ytick.direction': 'in'})
OUT = '/projects/sandbox/analysis-cp/out'
os.makedirs(OUT, exist_ok=True)
A = json.load(open('/projects/sandbox/analysis-cp/analysis.json'))
CL5 = ['健康', '已知故障', '未知 1', '未知 2', '未知 3']
COLS = ['#2e86c1', '#e67e22', '#8e44ad', '#16a085', '#c0392b']


def save(fig, n):
    for e in ('png', 'pdf', 'svg'):
        fig.savefig(f'{OUT}/{n}.{e}', bbox_inches='tight')
    plt.close(fig)


def fig9():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    for ax, task, tag in zip(axes, ('50', '75'), ('(a) 100 % → 50 % 转速', '(b) 100 % → 75 % 转速')):
        D = A[f'{task}_decision']
        le, t, comp = np.array(D['log_e']), D['t'], np.array(D['composition'])
        o = np.argsort(le)
        for k, q in enumerate(o):
            maj = int(comp[q].argmax())
            ax.bar(k, le[q] - le.min() + 0.15, bottom=le.min() - 0.15, color=COLS[maj], edgecolor='black', linewidth=0.6)
            lab = f'已知类 {D["vmap"][str(q)]}' if str(q) in D['vmap'] else f'未知组 {D["group"][str(q)]}'
            ax.text(k, le[q] + 0.03, lab, ha='center', fontsize=6.5, rotation=90, va='bottom')
        ax.axhline(t, color='black', linestyle='--', linewidth=1.1)
        ax.text(-0.45, t + 0.02, 'Otsu 阈值 t', ha='left', va='bottom', fontsize=8.5, bbox=dict(fc='white', ec='none', pad=1))
        ax.set_xticks(range(len(o))); ax.set_xticklabels([f'簇{q}' for q in o], fontsize=7.5)
        ax.set_ylabel('log e_j'); ax.set_title(tag, fontsize=10.5); ax.set_ylim(le.min() - 0.15, le.max() + 0.6)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(fc=c, ec='black', label=f'主要成分：{n}') for c, n in zip(COLS, CL5)], fontsize=7, frameon=False,
                   loc='upper left')
    fig.text(0.01, -0.05, '注：C1 组合 fold a、种子 0。柱按 log e_j 从小到大排列，颜色为簇内多数样本的真实类别（只用于说明），柱上文字为方法的判定结果。',
             fontsize=8)
    fig.tight_layout(); save(fig, 'fig9_簇级判定示意')


def fig10():
    import eval_cmp75 as E
    conf = np.zeros((5, 3))
    for sp in E.EV.SPL:
        ye, pool, known, unknown = E.split_truth75(sp)
        for s in (0, 1, 2):
            z = np.load(f'{E.RUNS}/C75_OVANET_{sp}_s{s}/pred_cmp.npz')
            f = z['final']; pr = np.where(f == 0, 0, np.where(f == 1, 1, 2))
            for t in range(5):
                for p in range(3):
                    conf[t, p] += np.sum((ye == t) & (pr == p))
    M = [np.array(A['75_confusion_v1']), conf / conf.sum(1, keepdims=True)]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    for ax, m, tag in zip(axes, M, ('(a) 本文方法（仅簇级判定）', '(b) OVANet')):
        ax.imshow(m, cmap='Blues', vmin=0, vmax=1)
        for i in range(5):
            for j in range(3):
                ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=8.5, color='white' if m[i, j] > 0.6 else 'black')
        ax.set_xticks(range(3)); ax.set_xticklabels(['判为\n健康', '判为\n已知故障', '判为\n未知'])
        ax.set_yticks(range(5)); ax.set_yticklabels(['真实：' + c for c in CL5]); ax.set_title(tag, fontsize=10.5)
    fig.text(0.01, -0.04, '注：100 % → 75 % 转速，6 个划分；(a) 种子 0–9，(b) 种子 0–2。按行归一化。', fontsize=8)
    fig.tight_layout(); save(fig, 'fig10_混淆矩阵')


def fig11():
    import run75, baseline as BL
    import v41
    from v41 import v33, v40
    from sklearn.manifold import TSNE
    v33.load = run75.load75
    d = run75.load75('C1_folda')
    s = np.load('/projects/sandbox/data-cs75-v1/splits/cs75_C1_folda.npz')
    Fz = np.load('/projects/sandbox/feat-cs75-v1/features_cs75_v1.npz')
    cols = [list(Fz['names']).index(n) for n in BL.kept]
    X = Fz['F'][:, cols].copy()
    for j, n in enumerate(BL.kept):
        if n in BL.LOGSET:
            X[:, j] = np.log(X[:, j])
    part = s['part_tgt']
    idx = np.concatenate([s['meta_src']['pool_index'], s['meta_tgt']['pool_index'][part == 0]])
    Xr = X[idx]; Xr = (Xr - Xr.mean(0)) / np.maximum(Xr.std(0), 1e-12)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    v41.ARMS = {'PL-cat': (False, 'cat')}
    o, preds = v41.run_job('C1_folda', 0, d=d)
    Z3 = v40.ztilde(preds['PL-cat_zs'].astype(float), preds['PL-cat_za'].astype(float), preds['PL-cat_ze'].astype(float))
    R3 = v40.concat(X3, Z3)
    reps = [Xr, np.concatenate([X3[0], X3[1]]), np.concatenate([R3[0], R3[1]])]
    ns = len(d['Xs'])
    y = np.concatenate([d['ys'], d['ya']])
    dom = np.r_[np.zeros(ns), np.ones(len(d['ya']))]
    rng = np.random.default_rng(0)
    sel = np.sort(np.concatenate([rng.choice(np.where(dom == 0)[0], 700, replace=False), np.where(dom == 1)[0]]))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for ax, R, tag in zip(axes, reps, ('(a) 原始特征（全局标准化）', '(b) 按域对齐后', '(c) 伪标签对比学习后')):
        E2 = TSNE(2, init='pca', random_state=0, perplexity=30).fit_transform(R[sel])
        for c in range(5):
            for dm, mk in ((0, 'o'), (1, '^')):
                m = (y[sel] == c) & (dom[sel] == dm)
                ax.scatter(E2[m, 0], E2[m, 1], s=6 if dm == 0 else 9, marker=mk, color=COLS[c], alpha=0.55 if dm == 0 else 0.85,
                           linewidths=0, label=f'{CL5[c]}（{"源域" if dm == 0 else "目标域"}）' if c < 2 or dm == 1 else None)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tag, fontsize=10.5)
    axes[2].legend(fontsize=7, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5), markerscale=2)
    fig.text(0.01, -0.04, '注：100 % → 75 % 转速，C1 组合 fold a、种子 0。圆点为源域（100 %，随机取 700 个），三角为目标域 T_adapt。'
             '颜色为真实类别（只用于说明）。', fontsize=8)
    fig.tight_layout(); save(fig, 'fig11_tSNE')
    return float(o['PL-cat']['final_eval']['H'])


def fig12():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axes[0]
    w = 0.38
    for k, (task, col) in enumerate((('50', '#7f8c8d'), ('75', '#c0392b'))):
        m = np.array([a['m'] for a in A[f'{task}_count']])
        vals = np.arange(1, 10)
        ax.bar(vals + (k - 0.5) * w, [np.mean(m == v) for v in vals], w, color=col, edgecolor='black', linewidth=0.5,
               label=f'100 % → {task} %（均值 {m.mean():.2f}）')
    ax.axvline(3, color='black', linestyle='--', linewidth=1); ax.text(3.1, 0.5, '真实未知类数 3', fontsize=8.5)
    ax.set_xticks(range(1, 10)); ax.set_xlabel('估计的未知类数 m'); ax.set_ylabel('运行比例'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('(a) 未知类数估计的分布', fontsize=10.5)
    ax = axes[1]
    x = np.arange(2)
    a1 = [np.mean([a['clu'] for a in A[f'{t}_count']]) for t in ('50', '75')]
    a2 = [np.mean([a['clu_k3'] for a in A[f'{t}_count'] if a['clu_k3'] is not None]) for t in ('50', '75')]
    ax.bar(x - 0.2, a1, 0.38, color='#e67e22', edgecolor='black', linewidth=0.6, label='自动确定（ρs 截断）')
    ax.bar(x + 0.2, a2, 0.38, color='#bdc3c7', edgecolor='black', linewidth=0.6, hatch='///', label='给定真实 k = 3')
    for xi, v1, v2 in zip(x, a1, a2):
        ax.text(xi - 0.2, v1 + 0.01, f'{v1:.3f}', ha='center', fontsize=8); ax.text(xi + 0.2, v2 + 0.01, f'{v2:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['100 % → 50 %', '100 % → 75 %']); ax.set_ylim(0, 1); ax.set_ylabel('未知聚类准确率')
    ax.legend(frameon=False, fontsize=8, loc='upper left'); ax.set_title('(b) 不预知类数的代价', fontsize=10.5)
    fig.text(0.01, -0.05, '注：仅簇级判定，6 个划分 × 种子 0–9；(b) 中两种做法的簇和已知 / 未知判定完全相同，只改变未知簇的合并方式。', fontsize=8)
    fig.tight_layout(); save(fig, 'fig12_未知类数')


if __name__ == '__main__':
    fig9(); fig10(); fig12()
    print(sorted(os.listdir(OUT)))
