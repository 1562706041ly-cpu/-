"""Build the 3-slide progress report (Chinese). Run: PYTHONPATH=../.work/pptx-lib python3 make_ppt.py"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

FONT = '微软雅黑'
NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x59, 0x59, 0x59)
CARD = RGBColor(0xEE, 0xF3, 0xF9)
ACCENT = RGBColor(0xC5, 0x5A, 0x11)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
WARN = []


def est_lines(text, width_in, size_pt):
    """Rough line count: CJK chars ~1 em, ASCII ~0.55 em."""
    per_line = width_in * 72 / size_pt
    lines = 0
    for para in text.split('\n'):
        em = sum(1.0 if ord(ch) > 0x2E80 else 0.55 for ch in para)
        lines += max(1, -(-int(em * 100) // int(per_line * 100)))
    return lines


def textbox(slide, x, y, w, h, paras, size=13, color=DARK, bold_first=False, fill=None, inset=0.12, name=''):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)) if fill else \
        slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shp.fill.solid(); shp.fill.fore_color.rgb = fill; shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(inset); tf.margin_top = tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    total = 0.0
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = dict(t=p)
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sz = p.get('size', size)
        run = para.add_run(); run.text = p['t']
        run.font.name = FONT; run.font.size = Pt(sz); run.font.bold = p.get('bold', False)
        run.font.color.rgb = p.get('color', color)
        rpr = run._r.get_or_add_rPr()
        for tag in ('a:ea', 'a:latin'):
            el = rpr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}' + tag.split(':')[1])
            if el is None:
                el = rpr.makeelement('{http://schemas.openxmlformats.org/drawingml/2006/main}' + tag.split(':')[1], {})
                rpr.append(el)
            el.set('typeface', FONT)
        para.space_after = Pt(p.get('after', 4))
        para.line_spacing = 1.1
        total += est_lines(p['t'], w - 2 * inset - 0.05, sz) * sz * 1.1 * 1.2 / 72 + p.get('after', 4) / 72
    if total > h - 0.12:
        WARN.append(f'{name}: estimated {total:.2f} in > box {h:.2f} in')
    return shp


def header(slide, title, sub, page):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background(); bar.shadow.inherit = False
    textbox(slide, 0.45, 0.12, 12.4, 0.75, [dict(t=title, size=26, bold=True, color=WHITE)], name='title')
    textbox(slide, 0.45, 1.02, 12.4, 0.45, [dict(t=sub, size=13, color=GREY)], name='sub')
    textbox(slide, 12.3, 7.05, 0.8, 0.35, [dict(t=f'{page}/3', size=11, color=GREY)], name='page')


def card(slide, x, y, w, h, title, items, size=13, name=''):
    textbox(slide, x, y, w, h, [dict(t=title, size=size + 3, bold=True, color=NAVY, after=6)] +
            [dict(t='• ' + s, size=size, after=5) for s in items], fill=CARD, name=name)


# ---------------- slide 1 ----------------
s = prs.slides.add_slide(BLANK)
header(s, '研究背景与问题', '课题:跨域条件下泵类设备未知故障的识别与类别发现', 1)
card(s, 0.45, 1.6, 6.05, 3.85, '背景与需求', [
    '泵是工业和舰船的关键设备,突发故障会导致停机,甚至引发连带损坏',
    '运行中会出现训练时没见过的新故障,闭集分类器只能把它们误判成某种已知故障',
    '设备重新安装、故障程度或工况变化都会改变振动分布,在源域训练的模型到目标设备上性能下降',
    '现场能拿到的有标签数据很少,目标设备的数据没有标签',
], name='s1-left')
card(s, 6.83, 1.6, 6.05, 3.85, '现有方法的不足', [
    '开集域适应(OVANet、IODAN 等)把所有未知故障合并成一个"未知"类,不能指出是哪种故障',
    '多阶段方法(Zhang 等 2025,MST)先拒绝、后聚类,两个阶段互不反馈',
    '视觉领域的广义类别发现(GCD、TRAILER、NCDLR)依赖大规模预训练,在少标签、从零训练的振动数据上缺少验证',
    '不少论文按窗口随机划分数据,同一记录的窗口同时进入训练和测试,结果偏高',
], name='s1-right')
textbox(s, 0.45, 5.7, 12.43, 1.2, [
    dict(t='研究问题', size=16, bold=True, color=WHITE, after=4),
    dict(t='在跨域、少标签的条件下,同时做到:① 识别已知故障;② 检出未知故障;③ 把多个未知故障按类别分开。',
         size=15, color=WHITE),
], fill=NAVY, name='s1-band')

# ---------------- slide 2 ----------------
s = prs.slides.add_slide(BLANK)
header(s, '研究内容与实验设计', '数据、方法与保证结论可信的评估协议', 2)
W, G, Y, H = 4.0, 0.21, 1.6, 5.3
card(s, 0.45, Y, W, H, '数据与任务设定', [
    'Bruinsma 等 2024 电机驱动离心泵数据集(Data in Brief)',
    'Motor 2,100% 转速,4 个振动通道,采样率 20 kHz',
    '域:不同故障程度 / 安装。源域为两个程度,目标域为留出的一个',
    '每个划分 2 个已知类 + 3 个未知类;源域已知类只有 10% 有标签',
    '3 种类别组合 × 2 折 = 6 个划分,每个划分 3 个随机种子',
], size=12, name='s2-c1')
card(s, 0.45 + W + G, Y, W, H, '方法', [
    '基线 E0 / E0′:1-D CNN 对比学习 + 半监督 k-means;E0′ 训练时使用目标域无标签数据',
    '提出方法 E4:固定 ETF 原型(2 个已知 + 3 个未知槽);门控把目标样本分为可靠已知、可靠未知、不确定三路;可靠未知按均衡分配进入 3 个未知槽;第三章的可靠度模块生成强视图',
    '消融:E2(无自适应阶段)、E3(未知类改用 k-means)',
    '对比方法:TRAILER、NCDLR、OVANet',
], size=12, name='s2-c2')
card(s, 0.45 + 2 * (W + G), Y, W, H, '评估协议', [
    '按记录划分:目标域分为 T_adapt(训练时使用,无标签)和 T_eval(只用于评估)',
    '预注册:方法、超参数和判定规则先登记、后实验;附录 A0–A2.6 记录全过程',
    '超参数只用源域已知类标签选取,未知类标签不参与调参',
    '75% 转速数据已封存(记录 sha256),留作最终确认',
    '指标:H(已知准确率与未知召回的调和平均)、未知聚类准确率、NMI',
], size=12, name='s2-c3')

# ---------------- slide 3 ----------------
s = prs.slides.add_slide(BLANK)
header(s, '当前结果与下一步', '预注册实验已完成;目前处于探索性改进阶段', 3)
cd = CategoryChartData()
cats = ['E0', 'E0′', 'E4(提出)', 'NCDLR', 'TRAILER', 'OVANet']
vals = [0.651, 0.665, 0.298, 0.559, 0.139, 0.042]
cd.categories = cats
cd.add_series('H', vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.45), Inches(1.55), Inches(5.3), Inches(3.9), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = '预注册结果:H(6 个划分 × 3 个种子)'
tp = ch.chart_title.text_frame.paragraphs[0]
tp.runs[0].font.size = Pt(13); tp.runs[0].font.bold = True; tp.runs[0].font.name = FONT; tp.runs[0].font.color.rgb = NAVY
va = ch.value_axis; va.maximum_scale = 0.8; va.minimum_scale = 0; va.has_major_gridlines = False
va.tick_labels.font.size = Pt(10); va.tick_labels.font.name = FONT
ca = ch.category_axis; ca.tick_labels.font.size = Pt(10); ca.tick_labels.font.name = FONT
plot = ch.plots[0]; plot.gap_width = 60; plot.has_data_labels = True
dl = plot.data_labels; dl.number_format = '0.000'; dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(10); dl.font.name = FONT
for i, pt in enumerate(plot.series[0].points):
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = ACCENT if i == 2 else (NAVY if i < 2 else RGBColor(0x8F, 0xAA, 0xC8))
textbox(s, 0.45, 5.55, 5.3, 1.4, [
    dict(t='结论:提出的 E4 没有超过基线 E0′,预注册的两项检验(P1、P2)均未通过;'
           '三个移植的视觉方法也都低于 E0′。负结果按预注册如实报告。', size=12, color=DARK),
], fill=CARD, name='s3-cap')
X2, W2 = 6.05, 6.83
card(s, X2, 1.55, W2, 1.9, '原因诊断(探索性)', [
    '固定 ETF + 已知类交叉熵把未知样本压到已知原型附近,已知/未知区分的 AUROC 从 0.81 降到 0.50',
    '只用源域定的阈值偏宽:收进 77–92% 的窗口,而真实已知只占 41–54%',
    '叶轮故障和健康难以区分,叶轮的未知召回约 0.15',
], size=12, name='s3-diag')
card(s, X2, 3.55, W2, 1.75, '新方向(探索性)', [
    '在目标域分数上自适应定阈值(Otsu):H 0.683',
    '人工特征 + 已知类内复筛:H 0.732,叶轮召回 0.27 → 0.84(提升尚未超出种子波动)',
    '按 ISO 10816-7、ISO 13373-3 和故障机理整理了有文献依据的人工特征清单',
], size=12, name='s3-new')
card(s, X2, 5.4, W2, 1.55, '下一步', [
    '冻结人工特征清单并登记,再在 100% 转速数据上开发',
    '拟增加跨转速设定:100% → 50% 开发,100% → 75%(封存数据)确认',
    '改进"哪一簇是新故障"的判定规则,并用多个种子检验',
], size=12, name='s3-next')

prs.save('课题进展汇报.pptx')
print('saved;', 'WARN:' if WARN else 'no overflow warnings', *WARN, sep='\n')
