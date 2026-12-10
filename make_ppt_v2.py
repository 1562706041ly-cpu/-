"""3-slide stage summary (Chinese). Run: PYTHONPATH=../.work/pptx-lib python3 make_ppt_v2.py"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

FONT = '微软雅黑'
NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x59, 0x59, 0x59)
CARD = RGBColor(0xEE, 0xF3, 0xF9)
STEP = RGBColor(0xDD, 0xE8, 0xF4)
ACCENT = RGBColor(0xC5, 0x5A, 0x11)
LIGHT = RGBColor(0x8F, 0xAA, 0xC8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
A_NS = '{http://schemas.openxmlformats.org/drawingml/2006/main}'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
WARN = []


def set_font(run, size, bold=False, color=DARK):
    run.font.name = FONT; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ('ea', 'latin'):
        el = rpr.find(A_NS + tag)
        if el is None:
            el = rpr.makeelement(A_NS + tag, {}); rpr.append(el)
        el.set('typeface', FONT)


def est_h(text, width_in, size):
    per_line = width_in * 72 / size
    lines = 0
    for para in text.split('\n'):
        em = sum(1.0 if ord(ch) > 0x2E80 else 0.55 for ch in para)
        lines += max(1, -(-int(em * 100) // int(per_line * 100)))
    return lines * size * 1.1 * 1.2 / 72


def box(slide, x, y, w, h, paras, size=12, fill=None, name='', inset=0.12, align=None, anchor=MSO_ANCHOR.TOP, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE if fill is not None or line else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h)) if (fill is not None or line) else \
        slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None or line:
        if fill is not None:
            shp.fill.solid(); shp.fill.fore_color.rgb = fill
        else:
            shp.fill.background()
        if line:
            shp.line.color.rgb = line; shp.line.width = Pt(1)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(inset); tf.margin_top = tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = anchor
    total = 0.0
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = dict(t=p)
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sz = p.get('size', size)
        r = para.add_run(); r.text = p['t']
        set_font(r, sz, p.get('bold', False), p.get('color', DARK))
        para.space_after = Pt(p.get('after', 3)); para.line_spacing = 1.1
        if align: para.alignment = align
        total += est_h(p['t'], w - 2 * inset - 0.05, sz) + p.get('after', 3) / 72
    if total > h - 0.1:
        WARN.append(f'{name}: est {total:.2f} > {h:.2f}')
    return shp


def header(slide, title, sub, page):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background(); bar.shadow.inherit = False
    box(slide, 0.45, 0.12, 12.4, 0.75, [dict(t=title, size=26, bold=True, color=WHITE)], name='title')
    box(slide, 0.45, 1.0, 12.4, 0.42, [dict(t=sub, size=12, color=GREY)], name='sub')
    box(slide, 12.3, 7.05, 0.8, 0.35, [dict(t=f'{page}/3', size=11, color=GREY)], name='page')


def card(slide, x, y, w, h, title, items, size=12, name=''):
    return box(slide, x, y, w, h, [dict(t=title, size=size + 3, bold=True, color=NAVY, after=5)] +
               [dict(t='• ' + s, size=size, after=4) for s in items], fill=CARD, name=name)


def arrow(slide, x, y, w=0.32, h=0.26):
    a = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = LIGHT; a.line.fill.background(); a.shadow.inherit = False


def table(slide, x, y, w, rows, col_w, size=11, row_h=0.32, bold_row=None, name=''):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    for j, cw in enumerate(col_w):
        gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = gt.cell(i, j); c.text = ''
            c.margin_left = c.margin_right = Inches(0.05); c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(val)
            hdr = i == 0
            set_font(r, size, bold=hdr or (bold_row is not None and i == bold_row), color=WHITE if hdr else DARK)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if hdr else (STEP if (bold_row is not None and i == bold_row) else WHITE)
    return gt


# ---------------- slide 1: data + method v1 ----------------
s = prs.slides.add_slide(BLANK)
header(s, '数据处理与方法 v1 流程', '任务:跨工况开放集故障诊断——源域少量已知标签,目标域无标签且含未知故障,要把未知故障按类别分开', 1)
card(s, 0.45, 1.5, 5.6, 5.45, '数据处理', [
    '数据集:Bruinsma 等 2024 电机驱动离心泵(Data in Brief),Motor 2,4 个振动通道,20 kHz',
    '域:工况(转速及水力工况)。源域 100 %(1480 rpm),目标域 50 %(740 rpm);75 % 封存,留作最终确认',
    '16 个安装、6 类;每类别组合 2 个已知 + 3 个未知;3 种组合 × 2 折 × 3 种子 = 18 个运行',
    '按记录(60 s 测量)划分:目标域分 T_adapt(训练用、无标签)和 T_eval(只评估);源域已知类 10 % 有标签',
    '异常列剔除:任一通道 RMS 偏离文件夹中位数 > 20 %;每安装每域 160 个窗口,共 5120 个',
    '人工特征 260 个(ISO 10816-7、ISO 13373-3、经典统计特征、阶次、轴承包络、电磁、跨通道),冻结后计算,去冗余保留 222 个;转频按无转速计方法估计,全部在 ±5 rpm 内',
], size=12, name='s1-data')
steps = [
    ('① 按域标准化', '特征取对数,源域、目标域各自标准化,L2 归一化——去掉工况造成的整体偏移'),
    ('② 目标域过分割', '在 T_adapt 上 k-means,K = 10(多于真实类别数),每簇更纯'),
    ('③ 分布距离匹配', '每个目标簇到每个源域已知类的弦距离能量距离 E(j, c)'),
    ('④ 簇级 Otsu 判定', '对 10 个簇的 log e_j 做 Otsu 分割:近的判已知(可多簇对一类),远的判未知'),
    ('⑤ 未知簇合并', '未知簇两两距离 ≤ 源域"同类拆半距离" ρ_s 时合并,得到各个未知类别'),
]
X, W = 6.3, 6.58
box(s, X, 1.45, W, 0.48, [dict(t='方法 v1(不训练神经网络,已冻结)', size=15, bold=True, color=NAVY)], name='s1-flowtitle')
y = 1.95; hstep = 0.74
for i, (t, d) in enumerate(steps):
    box(s, X, y, W, hstep, [dict(t=t, size=13, bold=True, color=NAVY, after=2), dict(t=d, size=11)], fill=STEP, name=f's1-step{i}')
    y += hstep
    if i < len(steps) - 1:
        arrow(s, X + W / 2 - 0.16, y + 0.01, h=0.2); y += 0.22
box(s, X, y + 0.06, W, 0.45, [dict(t='推断:T_eval 窗口判给最近的 T_adapt 簇,继承"已知类 c"或"未知类别 u"的判定', size=11, color=GREY)], name='s1-infer')

# ---------------- slide 2: results ----------------
s = prs.slides.add_slide(BLANK)
header(s, '实验结果与对照', '开发数据 100 % → 50 %,6 个划分 × 3 个种子;T_eval 上评估;方法 v1 在全部对比运行之前冻结', 2)
cd = CategoryChartData()
cats = ['方法 v1', '下限\n(无目标适配)', 'E0′', 'OVANet', 'MFCL', 'SSL 编码器\n最好 (P1cat)']
vals = [0.780, 0.617, 0.006, 0.233, 0.139, 0.730]
cd.categories = cats; cd.add_series('H', vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.45), Inches(1.5), Inches(5.6), Inches(3.75), cd)
ch = gf.chart; ch.has_legend = False; ch.has_title = True
ch.chart_title.text_frame.text = 'H(18 个运行均值)'
set_font(ch.chart_title.text_frame.paragraphs[0].runs[0], 13, True, NAVY)
va = ch.value_axis; va.maximum_scale = 0.9; va.minimum_scale = 0; va.has_major_gridlines = False
va.tick_labels.font.size = Pt(10); va.tick_labels.font.name = FONT
ch.category_axis.tick_labels.font.size = Pt(9); ch.category_axis.tick_labels.font.name = FONT
pl = ch.plots[0]; pl.gap_width = 60; pl.has_data_labels = True
dl = pl.data_labels; dl.number_format = '0.000'; dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(10); dl.font.name = FONT
for i, pt in enumerate(pl.series[0].points):
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = ACCENT if i == 0 else (LIGHT if i in (1, 5) else NAVY)
box(s, 0.45, 5.35, 5.6, 1.6, [
    dict(t='三个对比方法的已知/未知阈值都只来自源域:跨工况后 E0′ 几乎全部判未知(已知准确率 0.003),MFCL 拒绝大部分已知窗口(0.092),OVANet 拒绝过少(未知召回 0.244)。', size=11, after=4),
    dict(t='OVANet、MFCL 的未知聚类给了真实未知类数 k = 3,方法 v1 没有得到这一信息。', size=11, color=GREY),
], fill=CARD, name='s2-note')
rows = [
    ['方法', '已知准确率', '未知召回', 'H', '未知聚类准确率'],
    ['方法 v1', '0.856', '0.749', '0.780', '0.558'],
    ['下限(无目标适配)', '0.709', '0.608', '0.617', '0.516'],
    ['E0′(GCD 式)', '0.003', '0.985', '0.006', '0.697*'],
    ['OVANet', '0.580', '0.244', '0.233', '0.155'],
    ['MFCL(2026)', '0.092', '0.760', '0.139', '0.522'],
]
table(s, 6.3, 1.5, 6.58, rows, [2.05, 1.12, 1.02, 0.95, 1.44], size=11, bold_row=1)
rows2 = [
    ['比较(H)', '差值', '95 % 置信区间', '判定'],
    ['v1 − 下限', '+0.163', '[+0.073, +0.254]', 'v1 更好'],
    ['v1 − E0′', '+0.773', '[+0.750, +0.796]', 'v1 更好'],
    ['v1 − OVANet', '+0.546', '[+0.436, +0.674]', 'v1 更好'],
    ['v1 − MFCL', '+0.641', '[+0.586, +0.683]', 'v1 更好'],
    ['v1(K=10)− 一对一(K=5)', '+0.097', '[+0.021, +0.159]', 'v1 更好'],
]
table(s, 6.3, 3.62, 6.58, rows2, [2.33, 0.95, 1.9, 1.4], size=11)
box(s, 6.3, 5.65, 6.58, 1.3, [
    dict(t='* E0′ 几乎把全部窗口(含已知类)都判为未知,其未知聚类准确率不能单独解读。', size=10, color=GREY, after=3),
    dict(t='自监督对比学习编码器(v4.0)接同一判定流程:P1 0.568、P1cat 0.730、P2 0.438、P2cat 0.631,均未超过方法 v1。', size=10, color=GREY, after=3),
    dict(t='局限:开发数据上的结果;K = 10 为开发阶段所选;划分相关、记录内伪重复,区间偏乐观。', size=10, color=GREY),
], name='s2-foot')

# ---------------- slide 3: innovations ----------------
s = prs.slides.add_slide(BLANK)
header(s, '目前的创新点', '每一点都对应一个已实测的失败现象;单个组件是已有方法,创新在于组合方式和所解决的问题', 3)
inn = [
    ('1  目标域自适应的簇级已知/未知判定',
     '把判定从"逐样本 + 源域阈值"改为"簇级 + 目标域 Otsu 阈值",阈值随目标域自动移动。',
     '依据:只用源域阈值的 E0′、OVANet、MFCL 跨工况后全部失败;方法 v1 的 H 比它们高 0.55–0.77。'),
    ('2  过分割 + 分布距离的多对一匹配',
     '目标域多分几个簇,用能量距离衡量簇与已知类的分布差异,允许多个簇归同一已知类。',
     '依据:K = 10 的方法 v1 比"已知 K = 5 + 一对一匹配"高 0.097,区间 [+0.021, +0.159]。'),
    ('3  未知故障按类别分开 + 源域校准的合并阈值',
     '用源域"同类拆半距离"决定哪些未知簇属于同一类,不把未知故障合成一类。',
     '依据:K = 15 时合并使未知聚类准确率提高 0.174;K = 10、15 时没有合错不同的未知类。'),
    ('4  机理驱动、按域标准化的人工特征',
     '阶次与包络特征以转频为单位,位置不随转速移动;按域标准化去掉工况造成的整体偏移。',
     '依据:去掉目标域适配后 H 从 0.780 降到 0.617;包络特征使无网络基线 H 从 0.363 升到 0.570。'),
]
y = 1.5; hh = 1.0
for i, (t, d, e) in enumerate(inn):
    box(s, 0.45, y, 7.6, hh, [dict(t=t, size=14, bold=True, color=NAVY, after=3), dict(t=d, size=11, after=2),
                             dict(t=e, size=11, color=ACCENT)], fill=CARD, name=f's3-inn{i}')
    y += hh + 0.12
card(s, 8.3, 1.5, 4.58, 2.55, '可写进论文的发现(负结果)', [
    '固定 ETF + 已知类交叉熵会坍缩:类内/类间散度比降到约 0.02,已知/未知区分失效',
    '小数据下从零训练的编码器(有监督、记录对比、纯自监督)都不如直接用人工特征',
    '只用源域定阈值,跨域后会全收或全拒',
], size=11, name='s3-neg')
card(s, 8.3, 4.17, 4.58, 2.78, '还需要补的', [
    '可部署的选 K 规则(K = 10 为开发阶段所选)',
    '75 % 转速封存数据上的一次性确认',
    '与 PLA-CLM 等阈值思路相近方法的对比',
    '对比学习如何真正起作用(方向 ②:第三章置信度增强;方向 ④:簇级分流引导)',
    '最终实验对象(柱塞泵)待确定',
], size=11, name='s3-todo')

prs.save('阶段总结.pptx')
print('saved', 'WARN:' if WARN else 'no overflow warnings', *WARN, sep='\n')
