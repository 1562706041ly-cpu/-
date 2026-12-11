"""Generate the draw.io flow chart of the current method (method v1 as teacher + method v2 pseudo-label pretraining).
Output: 当前方法流程.drawio (open at app.diagrams.net -> File -> Open from -> Device)."""
from xml.sax.saxutils import escape

cells, n = [], [1]


def nid():
    n[0] += 1
    return f'c{n[0]}'


def box(x, y, w, h, html, fill='#ffffff', stroke='#555555', fs=12, bold=False, dashed=False, align='center', font='#000000'):
    i = nid()
    st = (f'rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontSize={fs};fontColor={font};'
          f'align={align};verticalAlign=middle;arcSize=10;spacingLeft=6;spacingRight=6;' + ('fontStyle=1;' if bold else '') +
          ('dashed=1;' if dashed else ''))
    cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>')
    return i


def text(x, y, w, h, html, fs=14, color='#000000', bold=True, align='left'):
    return box(x, y, w, h, html, fill='none', stroke='none', fs=fs, bold=bold, align=align, font=color)


def arrow(a, b, label='', color='#333333', dashed=False, exit=None, entry=None, pts=None):
    i = nid()
    st = f'edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.6;strokeColor={color};fontSize=11;'
    if dashed:
        st += 'dashed=1;'
    if exit:
        st += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
    if entry:
        st += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
    geo = '<mxGeometry relative="1" as="geometry">'
    if pts:
        geo += '<Array as="points">' + ''.join(f'<mxPoint x="{px}" y="{py}" />' for px, py in pts) + '</Array>'
    geo += '</mxGeometry>'
    cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{st}" edge="1" parent="1" source="{a}" target="{b}">{geo}</mxCell>')
    return i


BLUE, BLUE_F = '#4a6fa5', '#eaf1fb'
GRN, GRN_F = '#3f8f4f', '#eaf6ec'
ORG, ORG_F = '#c0701c', '#fdf1e3'
PUR, PUR_F = '#7a4fa0', '#f3ecfa'
GRY_F = '#f5f5f5'

text(20, 10, 1500, 34, '当前方法流程:跨转速开集故障诊断(方法 v1 判定流程 + 方法 v2 伪标签预训练)', fs=18, align='center')

# ---------------- panel A: data
box(20, 60, 300, 640, '', fill='#fafbfd', stroke=BLUE, dashed=True)
text(30, 66, 280, 26, 'A  数据(Bruinsma 离心泵)', color=BLUE)
s = box(40, 100, 260, 90, '<b>源域:100 % 转速</b><br>已知类 2 个(健康 + 1 种故障)<br>每类 40–48 个有标签窗口', fill=BLUE_F, stroke=BLUE)
ta = box(40, 210, 260, 90, '<b>目标域 T_adapt:50 % 转速</b><br>无标签,含 3 个未知类<br>只用于适配(聚类、统计量)', fill=BLUE_F, stroke=BLUE)
te = box(40, 320, 260, 70, '<b>目标域 T_eval:50 % 转速</b><br>只用于最后评估', fill=BLUE_F, stroke=BLUE)
box(40, 410, 260, 70, '<b>75 % 转速</b>:封存<br>方法冻结后一次性确认', fill=GRY_F, stroke='#999999', dashed=True)
w = box(40, 500, 260, 70, '窗口:4 通道(振动 + 电流等)<br>2048 点;按记录划分', fill='#ffffff', stroke=BLUE)
box(40, 590, 260, 90, '<b>组合</b> C1 / C2 / C3 × 2 折 = 6 个划分<br>已知:健康 + 电机 BPFO / BPFI / 软脚<br>未知:叶轮、泵轴承、其余一类', fill='#ffffff', stroke=BLUE, fs=11)

# ---------------- panel B: features
box(340, 60, 300, 640, '', fill='#fbfdfb', stroke=GRN, dashed=True)
text(350, 66, 280, 26, 'B  手工特征(冻结清单 v1.0)', color=GRN)
f1 = box(360, 100, 260, 150, '<b>260 个特征 → 222 个</b><br>a ISO 10816-7 速度 RMS<br>b ISO 13373-3 频带<br>c Lei 2007 时 / 频统计<br>d 阶次特征(按转频归一)<br>e 包络:轴承 6309 / 6308<br>f 电气  g 通道间', fill=GRN_F, stroke=GRN, align='left')
f2 = box(360, 270, 260, 60, '源域内 Spearman |ρ| > 0.95 去冗余<br>(只用源域)', fill='#ffffff', stroke=GRN)
f3 = box(360, 350, 260, 90, '<b>预处理</b><br>对数(LOGSET)→ 按域标准化<br>(目标域用 T_adapt 统计量)<br>→ 去偏移 → L2 归一化', fill=GRN_F, stroke=GRN)
x = box(360, 460, 260, 50, '<b>x̃</b>:222 维对齐特征', fill='#ffffff', stroke=GRN, bold=False)
arrow(w, f1, exit=(1, 0.5), entry=(0, 0.5))
arrow(f1, f2); arrow(f2, f3); arrow(f3, x)

# ---------------- panel C: method v1 decision (teacher)
box(660, 60, 400, 640, '', fill='#fffcf8', stroke=ORG, dashed=True)
text(670, 66, 380, 26, 'C  方法 v1 判定流程(无损失、无网络)', color=ORG)
inp = box(680, 100, 360, 50, '输入表示:第 0 轮 = x̃;第 1–3 轮 = r', fill='#ffffff', stroke=ORG)
c1 = box(680, 170, 360, 50, '① T_adapt 上 k-means,K = 10', fill=ORG_F, stroke=ORG)
c2 = box(680, 240, 360, 60, '② 每个簇 j 与每个已知类 c 的能量距离 E(j, c)<br>(弦距离,每簇 ≤ 300 个窗口)', fill=ORG_F, stroke=ORG)
c3 = box(680, 320, 360, 70, '③ e_j = min_c E(j, c);对 log e_j 做 Otsu<br>→ 已知簇(多对一匹配到已知类)/ 未知簇<br>保护:每个已知类 ≥ 1 簇,至少 1 个未知簇', fill=ORG_F, stroke=ORG)
c4 = box(680, 410, 360, 70, '④ 未知簇合并:平均连接层次聚类<br>阈值 ρ_s = 源域已知类二分后两半能量距离的最大值<br>→ 未知类别 1 … m(m 不预先给定)', fill=ORG_F, stroke=ORG)
pl = box(680, 500, 360, 60, '<b>输出</b>:T_adapt 每个窗口的标签<br>(已知类 / 未知类别 j)= 伪标签', fill='#ffffff', stroke=ORG)
box(680, 580, 360, 100, '<b>方法 v1</b> = 第 0 轮(在 x̃ 上)直接推断<br>开发集 H 0.780(18 个运行)<br><font color="#a33">注意:K = 10 看过结果后选定,无部署规则</font>', fill=GRY_F, stroke='#999999', fs=11)
arrow(x, inp, exit=(1, 0.5), entry=(0, 0.5), pts=[(650, 485), (650, 125)])
arrow(inp, c1); arrow(c1, c2); arrow(c2, c3); arrow(c3, c4); arrow(c4, pl)

# ---------------- panel D: v2 pseudo-label pretraining
box(1080, 60, 420, 640, '', fill='#fcfaff', stroke=PUR, dashed=True)
text(1090, 66, 400, 26, 'D  方法 v2:伪标签预训练(第 1–3 轮)', color=PUR)
d1 = box(1100, 100, 380, 60, '置信度 w_i = 1 − d1 / d2(到最近 / 次近 k-means 中心)<br>只保留 w_i ≥ 中位数的 T_adapt 窗口', fill=PUR_F, stroke=PUR)
d2 = box(1100, 180, 380, 80, '<b>MLP 编码器</b> 222 → 256 → 128 → 64<br>投影头 64 → 64 → 32<br>Adam,lr 1e-3,每轮 1000 步', fill=PUR_F, stroke=PUR)
d3 = box(1100, 280, 380, 80, '<b>加权有监督对比损失 SupCon</b>(τ = 0.1)<br>每批:每个已知类 32 个源域有标签窗口<br>+ 128 个筛选后的 T_adapt 窗口(权重 w_i)', fill=PUR_F, stroke=PUR)
d4 = box(1100, 380, 380, 60, 'z → 按域标准化 → 去偏移 → L2 得 z̃', fill=PUR_F, stroke=PUR)
d5 = box(1100, 460, 380, 50, '<b>r = L2([L2(x̃), L2(z̃)])</b>  (手工 + 学到的特征拼接)', fill='#ffffff', stroke=PUR)
box(1100, 520, 380, 46, '<font color="#7a4fa0">← 实线:C 的伪标签进入 D;虚线:r 回到 C 重新判定(共 3 轮)</font>', fill='none', stroke='none', fs=11)
box(1100, 580, 380, 100, '<b>方法 v2</b> = 第 3 轮的判定<br>开发集 H 0.801(种子 0–2)/ 0.834(种子 3–9)<br><font color="#a33">相对 v1 的提升只在 v4.1r 一次登记比较中成立</font>', fill=GRY_F, stroke='#999999', fs=11)
arrow(pl, d1, exit=(1, 0.5), entry=(0, 0.75), pts=[(1054, 530), (1054, 145)])
arrow(d1, d2); arrow(d2, d3); arrow(d3, d4); arrow(d4, d5)
arrow(d5, inp, exit=(0, 0.5), entry=(1, 0.3), color=PUR, dashed=True, pts=[(1072, 485), (1072, 115)])

# ---------------- panel E: inference & evaluation
box(20, 720, 1480, 190, '', fill='#fafafa', stroke='#666666', dashed=True)
text(30, 726, 600, 26, 'E  推断与评估', color='#444444')
e1 = box(40, 760, 330, 70, 'T_eval 窗口 → 最终表示(v1: x̃;v2: 第 3 轮 r)<br>→ 判给最近的 k-means 中心', fill='#ffffff', stroke='#666666')
e2 = box(400, 760, 330, 70, '继承该簇的判定<br>→ <b>已知类</b>,或 <b>未知类别 j</b>(未知样本按类分开)', fill='#ffffff', stroke='#666666')
e3 = box(760, 750, 360, 90, '<b>指标</b>:已知准确率、未知召回、H(两者调和平均)<br>未知聚类准确率(匈牙利匹配)、NMI<br>划分级自助法 95 % 区间', fill='#ffffff', stroke='#666666', fs=11)
e4 = box(1150, 750, 330, 140, '<b>对比(cmp_v1 + cmp_v2,H)</b><br>v1 0.780 / v2 0.801<br>PLA-CLM 0.287、OVANet 0.233<br>DCC 0.193、MFCL 0.139<br>DANN 0.131、OSBP 0.074、E0′ 0.006<br>16 个登记判定:v1、v2 均优于新基线', fill=GRY_F, stroke='#999999', fs=11, align='left')
arrow(te, e1, exit=(0, 0.5), entry=(0, 0.5), pts=[(28, 355), (28, 795)])
arrow(e1, e2); arrow(e2, e3); arrow(e3, e4)
box(40, 850, 690, 50, '规则:每次运行前登记、只跑一次;不用目标标签调参;T_eval 不参与训练 / 聚类 / 阈值', fill='#ffffff', stroke='#999999', fs=11)

# data arrows
arrow(s, f1, exit=(1, 0.3), entry=(0, 0.2), color=BLUE)
arrow(ta, f1, exit=(1, 0.5), entry=(0, 0.8), color=BLUE)

xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net"><diagram name="当前方法流程" id="flow">'
       '<mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
       'page="1" pageScale="1" pageWidth="1540" pageHeight="940" math="0" shadow="0"><root><mxCell id="0" />'
       '<mxCell id="1" parent="0" />' + ''.join(cells) + '</root></mxGraphModel></diagram></mxfile>\n')
open('/projects/sandbox/flow-drawio-v2/当前方法流程.drawio', 'w', encoding='utf-8').write(xml)
print(len(cells), 'cells')
