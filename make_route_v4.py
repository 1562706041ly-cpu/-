"""Thesis technical route (v4). One editable draw.io file with two pages:
  page 1 论文技术路线（章节级）  page 2 方法总体框架（流程级）
Also writes PNG previews (matplotlib, Noto Serif SC) of both pages for checking the layout.
Usage: python make_route_v4.py   -> 技术路线_v4.drawio, preview_p1.png, preview_p2.png
"""
import os
import re
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))

BL, BLF = '#3b6aa0', '#e8f0fa'
GR, GRF = '#3f8f4f', '#e9f5ec'
OR, ORF = '#c0701c', '#fdf0e1'
PU, PUF = '#7a4fa0', '#f2ebf9'
RD, RDF = '#b03a2e', '#fbe9e8'
GY, GYF = '#777777', '#f3f3f3'
HDR = '#f7e29a'


SYM = [('x̃', 'x<sub>a</sub>'), ('z̃', 'z<sub>a</sub>'), ('ŷ′', 'y′'), ('ŷ', 'y'), ('Sc⁽⁰⁾', 'Sc(0)'), ('Sc⁽¹⁾', 'Sc(1)'),
       ('ρs', 'ρ<sub>s</sub>'), ('j*', 'j<sup>*</sup>'), ('c*', 'c<sup>*</sup>')]


def sym(t):
    for a, b in SYM:
        t = t.replace(a, b)
    return t


class Page:
    def __init__(self, name):
        self.name, self.cells, self.items, self.n = name, [], [], 1

    def nid(self):
        self.n += 1
        return f'{self.name[:2]}{self.n}'

    def box(self, x, y, w, h, html, fill='#ffffff', stroke='#555555', fs=13, bold=False, dashed=False, align='center',
            font='#000000', rounded=1, sw=1.2):
        html = sym(html)
        i = self.nid()
        st = (f'rounded={rounded};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};fontSize={fs};'
              f'fontColor={font};align={align};verticalAlign=middle;arcSize=8;spacingLeft=6;spacingRight=6;'
              f'fontFamily=SimSun;' + ('fontStyle=1;' if bold else '') + ('dashed=1;' if dashed else ''))
        self.cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>')
        self.items.append(('box', dict(x=x, y=y, w=w, h=h, html=html, fill=fill, stroke=stroke, fs=fs, bold=bold,
                                       dashed=dashed, align=align, rounded=rounded, sw=sw, font=font)))
        return i

    def group(self, x, y, w, h, title, stroke, hdr=HDR, fs=14):
        """dashed frame + header bar (literature style)."""
        self.box(x, y, w, h, '', fill='none', stroke=stroke, dashed=True, rounded=0, sw=1.5)
        return self.box(x + 8, y + 8, w - 16, 32, f'<b>{title}</b>', fill=hdr, stroke=stroke, fs=fs, rounded=0)

    def arrow(self, a, b, label='', color='#333333', dashed=False, exit=None, entry=None, pts=None, p0=None, p1=None):
        label = label.replace('x̃', 'xa').replace('ŷ′', 'y′').replace('ŷ', 'y')
        i = self.nid()
        st = (f'edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.6;strokeColor={color};'
              f'fontSize=12;fontFamily=SimSun;labelBackgroundColor=#ffffff;')
        if dashed:
            st += 'dashed=1;'
        if exit:
            st += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
        if entry:
            st += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
        g = '<mxGeometry relative="1" as="geometry">'
        if pts:
            g += '<Array as="points">' + ''.join(f'<mxPoint x="{px}" y="{py}" />' for px, py in pts) + '</Array>'
        g += '</mxGeometry>'
        self.cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{st}" edge="1" parent="1" source="{a}" '
                          f'target="{b}">{g}</mxCell>')
        self.items.append(('arrow', dict(p0=p0, p1=p1, pts=pts or [], label=label, color=color, dashed=dashed)))
        return i

    def xml(self, W, H):
        return (f'<diagram name="{self.name}" id="{self.name[:2]}"><mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" '
                f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" '
                f'pageHeight="{H}" math="0" shadow="0"><root><mxCell id="0" /><mxCell id="1" parent="0" />'
                + ''.join(self.cells) + '</root></mxGraphModel></diagram>')


def mid(b, side):
    x, y, w, h = b
    return {'t': (x + w / 2, y), 'b': (x + w / 2, y + h), 'l': (x, y + h / 2), 'r': (x + w, y + h / 2)}[side]


# =================================================================== page 1: chapter-level route
def page1():
    P = Page('论文技术路线')
    W = 1260
    P.box(20, 10, W - 40, 40, '<b>基于簇级判定与对比学习的开放集跨工况故障诊断方法研究——技术路线</b>', fill='none',
          stroke='none', fs=20)
    L = 30          # chapter label column
    X0 = 150
    CW = W - X0 - 30

    def chap(y, h, t):
        P.box(L, y, 100, h, f'<b>{t}</b>', fill='#dfe6ee', stroke='#5b6b7b', fs=14, rounded=0)

    # ---- chapter 1
    y = 70
    chap(y, 90, '第 1 章<br>绪论')
    b1 = [P.box(X0 + k * (CW // 3), y, CW // 3 - 20, 90, t, fill=GYF, stroke=GY, fs=13) for k, t in enumerate([
        '<b>研究背景与意义</b><br>液压泵等设备工况多变<br>实测故障标签少，存在未知故障',
        '<b>国内外研究现状</b><br>变工况迁移诊断 · 开集 / 通用域适应<br>对比学习 · 未知类数估计',
        '<b>关键问题</b><br>① 跨工况分布偏移 ② 未知故障拒识<br>③ 未知类数未知 ④ 伪标签成块错误'])]
    # ---- chapter 2
    y2 = 190
    chap(y2, 80, '第 2 章<br>理论基础')
    w4 = CW // 4
    b2 = [P.box(X0 + k * w4, y2, w4 - 20, 80, t, fill=GYF, stroke=GY, fs=13) for k, t in enumerate([
        '<b>迁移学习</b><br>无监督 / 开集域自适应<br>问题形式化',
        '<b>对比学习</b><br>SimCLR · 有监督对比<br>损失 SupCon',
        '<b>统计判别工具</b><br>能量距离 · Otsu 阈值<br>层次聚类',
        '<b>评价与实验规范</b><br>已知准确率 · 未知召回 · H<br>开发集 / 封存集，先登记'])]
    P.arrow(b1[1], b2[1], p0=(X0 + CW // 2 - 10, y + 90), p1=(X0 + CW // 2 - 10, y2))

    # ---- chapters 3-5 (three columns)
    y3, h3 = 305, 430
    chap(y3, h3, '第 3–5 章<br><br>方法研究')
    cw = CW // 3
    cols = []
    spec = [
        ('第 3 章  簇级开集判定（核心）', BL, BLF,
         '源域阈值跨工况失效<br>未知类数事先未知',
         ['<b>物理先验特征 + 按域对齐</b><br>阶次 · 包络 · 时域统计（222 维）',
          '<b>过分割聚类 + 能量距离</b><br>K = 10，簇—类分布距离 E(j, c)',
          '<b>目标域 Otsu 自适应阈值</b><br>已知簇 / 未知簇判定',
          '<b>源域尺度 ρs 合并</b><br>自动确定未知类数'],
         '离心泵 100 % → 50 % / 75 %<br>基线对比（信号输入 / 同输入）<br>消融 · 抗噪 · 多迁移任务'),
        ('第 4 章  伪标签对比学习', GR, GRF,
         '手工特征表示能力有限<br>需要类条件跨域对齐',
         ['<b>置信度筛选伪标签</b><br>w = 1 − d1 / d2，取前 50 %',
          '<b>加权有监督对比损失</b><br>源域真标签 + 目标域伪标签',
          '<b>拼接表示 r = [x̃, z̃]</b><br>重新执行簇级判定',
          '<b>判定—训练交替迭代</b><br>3 轮 × 1000 步'],
         '50 % / 75 % / Paderborn<br>t-SNE 可视化<br>损失与编码器的消融'),
        ('第 5 章  判定引导的伪标签纠正', OR, ORF,
         '伪标签错误成块出现<br>置信度检测不到',
         ['<b>簇内二分检验</b><br>log E(h, Sc) > t → 改判未知',
          '<b>整簇复核</b><br>E(j, j*) > ρs → 整簇改判未知',
          '<b>只在第 1 轮纠正</b><br>避免后续轮次误伤',
          '<b>改判单元与未知簇</b><br>按 ρs 重新合并'],
         '机制分析：精确率 · 召回 · 误伤<br>开发集候选与选择规则'),
    ]
    for k, (t, c, cf, prob, steps, exp) in enumerate(spec):
        x = X0 + k * cw
        P.group(x, y3, cw - 20, h3, t, c, hdr=cf)
        pb = P.box(x + 18, y3 + 50, cw - 56, 46, prob, fill='#fff7f7', stroke=RD, fs=12)
        sb = []
        for j, s in enumerate(steps):
            sb.append(P.box(x + 18, y3 + 112 + j * 62, cw - 56, 50, s, fill=cf, stroke=c, fs=12))
            if j:
                P.arrow(sb[j - 1], sb[j], p0=(x + cw / 2 - 19, y3 + 112 + j * 62 - 12), p1=(x + cw / 2 - 19, y3 + 112 + j * 62))
        P.arrow(pb, sb[0], p0=(x + cw / 2 - 19, y3 + 96), p1=(x + cw / 2 - 19, y3 + 112))
        eb = P.box(x + 18, y3 + 360, cw - 56, 60, exp, fill='#ffffff', stroke=c, fs=12, dashed=True)
        P.arrow(sb[-1], eb, p0=(x + cw / 2 - 19, y3 + 348), p1=(x + cw / 2 - 19, y3 + 360))
        cols.append((x, sb))
    # inter-chapter arrows
    P.arrow(cols[0][1][3], cols[1][1][0], '伪标签', color=BL, exit=(1, 0.5), entry=(0, 0.5),
            p0=(X0 + cw - 38, y3 + 112 + 3 * 62 + 25), p1=(X0 + cw + 18, y3 + 137),
            pts=[(X0 + cw - 9, y3 + 112 + 3 * 62 + 25), (X0 + cw - 9, y3 + 137)])
    P.arrow(cols[2][1][3], cols[1][1][1], '纠正后伪标签（第 1 轮）', color=OR, exit=(0, 0.5), entry=(1, 0.5),
            p0=(X0 + 2 * cw + 18, y3 + 112 + 3 * 62 + 25), p1=(X0 + 2 * cw - 38, y3 + 112 + 62 + 25),
            pts=[(X0 + 2 * cw - 9, y3 + 112 + 3 * 62 + 25), (X0 + 2 * cw - 9, y3 + 112 + 62 + 25)])
    P.arrow(b2[2], cols[0][1][0], p0=(X0 + 2 * w4 + w4 / 2 - 10, y2 + 80), p1=(X0 + 2 * w4 + w4 / 2 - 10, y3))

    # ---- chapter 6
    y6 = 770
    chap(y6, 100, '第 6 章<br>跨设备验证')
    b6 = [P.box(X0 + k * w4, y6, w4 - 20, 100, t, fill=PUF, stroke=PU, fs=13, dashed=(k == 3)) for k, t in enumerate([
        '<b>MCC5 齿轮箱</b><br>3000 → 2000 rpm 开发<br>3000 → 1000 rpm 一次性确认',
        '<b>Paderborn 轴承</b><br>1500 → 900 rpm<br>适用范围边界（类内个体差异）',
        '<b>与基线的综合比较</b><br>OVANet · DCC · PLA-CLM 等<br>计算开销对比',
        '<b>柱塞泵实测数据</b><br>（待补充）<br>冻结方法原样确认'])]
    for k in range(3):
        P.arrow(cols[k][1][3], b6[k], p0=(X0 + k * cw + cw / 2 - 19, y3 + h3), p1=(X0 + k * w4 + w4 / 2 - 10, y6),
                exit=(0.5, 1), entry=(0.5, 0)) if False else None
    P.arrow(cols[1][1][3], b6[1], p0=(X0 + CW // 2 - 10, y3 + h3), p1=(X0 + CW // 2 - 10, y6))
    # ---- conclusion
    y7 = 900
    chap(y7, 60, '结论与展望')
    b7 = P.box(X0, y7, CW - 20, 60, '<b>总结</b>：按证据强弱归纳贡献（簇级判定 → 对比学习 → 伪标签纠正）'
               '<br><b>展望</b>：仿真辅助迁移 · 在线诊断 · 更多设备', fill=GYF, stroke=GY, fs=13)
    P.arrow(b6[1], b7, p0=(X0 + CW // 2 - 10, y6 + 100), p1=(X0 + CW // 2 - 10, y7))
    return P, W, 990


# =================================================================== page 2: method framework
def page2():
    P = Page('方法总体框架')
    W = 1500
    P.box(20, 10, W - 40, 40, '<b>本文方法总体框架</b>', fill='none', stroke='none', fs=20)
    gy, gh = 60, 490
    xs = [20, 385, 750, 1115]
    gw = 345
    titles = [('数据获取与特征构造', BL), ('簇级开集判定', BL), ('判定引导的伪标签纠正', OR), ('伪标签对比学习', GR)]
    for x, (t, c) in zip(xs, titles):
        P.group(x, gy, gw, gh, t, c)
    bw, bx = gw - 40, lambda k: xs[k] + 20

    def col(k, items, fill, stroke, y0=112, h=58, gap=16):
        out = []
        for j, s in enumerate(items):
            yy = y0 + j * (h + gap)
            out.append((P.box(bx(k), yy, bw, h, s, fill=fill, stroke=stroke, fs=12), (bx(k), yy, bw, h)))
            if j:
                P.arrow(out[j - 1][0], out[j][0], p0=mid(out[j - 1][1], 'b'), p1=mid(out[j][1], 't'))
        return out

    a = col(0, ['<b>源域</b>（工况 A）：已知类，少量有标签<br><b>目标域</b>（工况 B）：无标签，含未知故障',
                '<b>分窗</b>：目标域按记录分为 T_adapt / T_eval',
                '<b>物理先验特征</b><br>阶次谱 · 包络谱 · 时域统计 · ISO 频带',
                '<b>按域对齐</b>：对数 → 按域标准化<br>→ 去偏移 → L2 归一化，得 x̃',
                '<b>源域尺度 ρs</b>：每个已知类 2-means 二分<br>ρs = max_c E(Sc⁽⁰⁾, Sc⁽¹⁾)'], BLF, BL)
    b = col(1, ['<b>过分割聚类</b>：T_adapt 上 k-means，K = 5|C| = 10',
                '<b>簇—类能量距离</b><br>E(j, c) = 2E‖X−Y‖ − E‖X−X′‖ − E‖Y−Y′‖',
                '<b>开集分数</b>：e_j = min_c E(j, c)',
                '<b>目标域 Otsu 阈值 t</b>（对 log e_j）<br>log e_j ≤ t → 已知类 c*；否则 → 未知',
                '<b>未知簇合并</b>：平均链接，在 ρs 处截断<br>→ 未知组数 m（不需预知）'], BLF, BL)
    c = col(2, ['<b>簇内二分检验</b>：已知簇 2-means 分为两半 h<br>log E(h, Sc) > t → 可疑',
                '<b>整簇复核</b>：锚簇 j* = argmin E(j, Sc)<br>E(j, j*) > ρs → 整簇可疑',
                '<b>保护规则</b>：每个已知类至少保留一个单元',
                '<b>可疑单元改判未知</b>，与未知簇按 ρs 重新合并',
                '<b>输出纠正后伪标签 ŷ′</b>（只在第 1 轮）'], ORF, OR)
    d = col(3, ['<b>样本筛选</b>：置信度 w = 1 − d1 / d2 ≥ 中位数',
                '<b>编码器</b>：MLP 222 → 256 → 128 → 64<br>投影头 64 → 64 → 32',
                '<b>加权 SupCon 损失</b>（τ = 0.1）<br>源域真标签 + 目标域伪标签，锚点权重 w',
                '<b>表示更新</b>：z → 按域对齐得 z̃<br>r = L2([L2(x̃), L2(z̃)])',
                '<b>迭代</b>：在 r 上重新执行簇级判定<br>共 3 轮，每轮 1000 步'], GRF, GR)
    # stage links
    P.arrow(a[3][0], b[0][0], 'x̃', exit=(1, 0.5), entry=(0, 0.5), p0=mid(a[3][1], 'r'), p1=mid(b[0][1], 'l'),
            pts=[(xs[1] - 10, a[3][1][1] + 29), (xs[1] - 10, b[0][1][1] + 29)])
    P.arrow(a[4][0], b[4][0], 'ρs', color=BL, dashed=True, exit=(1, 0.5), entry=(0, 0.5), p0=mid(a[4][1], 'r'), p1=mid(b[4][1], 'l'))
    P.arrow(b[4][0], c[0][0], '伪标签 ŷ、阈值 t', exit=(1, 0.5), entry=(0, 0.5), p0=mid(b[4][1], 'r'), p1=mid(c[0][1], 'l'),
            pts=[(xs[2] - 10, b[4][1][1] + 29), (xs[2] - 10, c[0][1][1] + 29)])
    P.arrow(c[4][0], d[0][0], 'ŷ′', color=OR, exit=(1, 0.5), entry=(0, 0.5), p0=mid(c[4][1], 'r'), p1=mid(d[0][1], 'l'),
            pts=[(xs[3] - 10, c[4][1][1] + 29), (xs[3] - 10, d[0][1][1] + 29)])
    # feedback loop: d[4] -> b[0] (rounds 2-3), drawn under the frames
    fy = gy + gh + 30
    P.box(xs[2] - 60, fy + 4, 520, 26, '第 2、3 轮：用新表示 r 重新做簇级判定，得到的伪标签直接用于下一轮训练', fill='none', stroke='none', fs=12, font=GR)
    P.arrow(d[4][0], b[0][0], '', color=GR, dashed=True,
            exit=(0.5, 1), entry=(0.5, 0), p0=mid(d[4][1], 'b'), p1=mid(b[0][1], 't'),
            pts=[(mid(d[4][1], 'b')[0], fy), (xs[1] + 10, fy), (xs[1] + 10, 100), (mid(b[0][1], 't')[0], 100)])
    # ---- bottom: inference and evaluation
    by = fy + 40
    P.group(20, by, W - 40, 150, '推断与评估', PU, hdr='#e9dcf5')
    e = []
    texts = ['<b>推断</b>：T_eval 窗口归到第 3 轮的<br>最近簇中心，继承簇判定',
             '<b>输出</b>：已知类 c<br>或未知类别 j（未知样本按类分开）',
             '<b>评价指标</b>：已知准确率 · 未知召回 · H<br>未知聚类准确率 · NMI',
             '<b>验证</b>：离心泵 / 齿轮箱 / 轴承<br>基线对比 · 消融 · 机制分析']
    ew = (W - 80 - 3 * 30) / 4
    for k, t in enumerate(texts):
        xx = 40 + k * (ew + 30)
        e.append((P.box(xx, by + 55, ew, 75, t, fill=PUF, stroke=PU, fs=12), (xx, by + 55, ew, 75)))
        if k:
            P.arrow(e[k - 1][0], e[k][0], p0=mid(e[k - 1][1], 'r'), p1=mid(e[k][1], 'l'))
    return P, W, by + 170


# =================================================================== write drawio + previews
def strip(html):
    s = html.replace('<br>', '\n').replace('<sub>', '').replace('</sub>', '').replace('<sup>', '').replace('</sup>', '')
    return re.sub(r'<[^>]+>', '', s)


def preview(P, W, H, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fp = '/projects/sandbox/.work/fonts/NotoSerifSC.ttf'
    fm.fontManager.addfont(fp)
    plt.rcParams['font.family'] = fm.FontProperties(fname=fp).get_name()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    for kind, d in P.items:
        if kind == 'box':
            fc = 'none' if d['fill'] == 'none' else d['fill']
            ec = 'none' if d['stroke'] == 'none' else d['stroke']
            ls = '--' if d['dashed'] else '-'
            if d['rounded']:
                ax.add_patch(FancyBboxPatch((d['x'], d['y']), d['w'], d['h'], boxstyle='round,pad=0,rounding_size=6',
                                            fc=fc, ec=ec, ls=ls, lw=d['sw']))
            else:
                ax.add_patch(Rectangle((d['x'], d['y']), d['w'], d['h'], fc=fc, ec=ec, ls=ls, lw=d['sw']))
            t = strip(d['html'])
            if t:
                ha = 'left' if d['align'] == 'left' else 'center'
                xx = d['x'] + 6 if ha == 'left' else d['x'] + d['w'] / 2
                ax.text(xx, d['y'] + d['h'] / 2, t, ha=ha, va='center', fontsize=d['fs'] * 0.75, linespacing=1.25, color=d.get('font', 'black'),
                        fontweight='bold' if d['bold'] else 'normal')
        else:
            if d['p0'] is None:
                continue
            pts = [d['p0']] + list(d['pts']) + [d['p1']]
            xs, ys = zip(*pts)
            ax.plot(xs[:-1] + (xs[-1],), ys, color=d['color'], lw=1.2, ls='--' if d['dashed'] else '-')
            ax.annotate('', xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle='-|>', color=d['color'], lw=1.2))
            if d['label']:
                k = len(pts) // 2
                lx, ly = (pts[k - 1][0] + pts[k][0]) / 2, (pts[k - 1][1] + pts[k][1]) / 2
                ax.text(lx, ly, d['label'], fontsize=9, ha='center', va='center', color=d['color'],
                        bbox=dict(fc='white', ec='none', pad=1))
    fig.savefig(out)
    plt.close(fig)


if __name__ == '__main__':
    pages = [page1(), page2()]
    xml = '<mxfile host="app.diagrams.net" type="device">' + ''.join(P.xml(W, H) for P, W, H in pages) + '</mxfile>'
    open(os.path.join(HERE, '技术路线_v4.drawio'), 'w', encoding='utf-8').write(xml)
    for k, (P, W, H) in enumerate(pages, 1):
        preview(P, W, H, os.path.join(HERE, f'preview_p{k}.png'))
    import xml.dom.minidom
    xml.dom.minidom.parseString(open(os.path.join(HERE, '技术路线_v4.drawio'), encoding='utf-8').read().encode())
    print('ok', [len(P.cells) for P, _, _ in pages])
