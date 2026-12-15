"""Technical route of method v3 (draw.io, editable). Output: v3技术路线.drawio"""
from xml.sax.saxutils import escape

cells, n = [], [1]


def nid():
    n[0] += 1
    return f'c{n[0]}'


def box(x, y, w, h, html, fill='#ffffff', stroke='#555555', fs=13, bold=False, dashed=False, align='center', font='#000000', rounded=1):
    i = nid()
    st = (f'rounded={rounded};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontSize={fs};fontColor={font};'
          f'align={align};verticalAlign=middle;arcSize=8;spacingLeft=6;spacingRight=6;fontFamily=Microsoft YaHei;'
          + ('fontStyle=1;' if bold else '') + ('dashed=1;' if dashed else ''))
    cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>')
    return i


def text(x, y, w, h, html, fs=14, color='#000000', bold=True, align='left'):
    return box(x, y, w, h, html, fill='none', stroke='none', fs=fs, bold=bold, align=align, font=color)


def arrow(a, b, label='', color='#333333', dashed=False, exit=None, entry=None, pts=None):
    i = nid()
    st = f'edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.8;strokeColor={color};fontSize=12;fontFamily=Microsoft YaHei;'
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
    cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{st}" edge="1" parent="1" source="{a}" target="{b}">{g}</mxCell>')
    return i


BL, BLF = '#4a6fa5', '#eaf1fb'
GR, GRF = '#3f8f4f', '#eaf6ec'
OR, ORF = '#c0701c', '#fdf1e3'
PU, PUF = '#7a4fa0', '#f3ecfa'
RD, RDF = '#b03a2e', '#fbeaea'
GY = '#f4f4f4'

text(20, 10, 1500, 36, '方法 v3 技术路线:簇级开集判定 + 判定引导的伪标签纠正 + 伪标签对比预训练', fs=19, align='center')

# ---- layer 0: problem
p = box(40, 60, 1440, 60, '<b>问题</b>:跨转速开集故障诊断——源域(100 % 转速)只有 2 个已知类的少量标签;目标域(其他转速)无标签,含若干未知故障且未知类数未知;'
        '要求识别已知类、拒识未知,并把未知样本<b>按类别分开</b>', fill=GY, stroke='#888888', fs=13)

# ---- layer 1: data + features
text(40, 135, 300, 24, '① 数据与特征', color=BL)
d1 = box(40, 165, 330, 120, '<b>数据(Bruinsma 离心泵)</b><br>源域 100 %:每已知类 40–48 个有标签窗口<br>目标域 50 %:开发(T_adapt / T_eval 按记录划分)<br>目标域 75 %:封存,一次性确认<br>外部:Paderborn 1500 → 900 rpm', fill=BLF, stroke=BL, align='left', fs=12)
d2 = box(400, 165, 330, 120, '<b>物理先验手工特征(222 维)</b><br>ISO 频带 · 时 / 频统计 · 阶次(按转频归一)<br>包络谱 BPFO / BPFI(轴承 6309 / 6308)<br>电气 · 通道间;源域 Spearman 去冗余', fill=GRF, stroke=GR, align='left', fs=12)
d3 = box(760, 165, 330, 120, '<b>按域对齐</b><br>对数 → 按域标准化(目标用 T_adapt 统计量)<br>→ 去偏移 → L2 归一化<br>得到 x̃(跨转速后类别位置基本不变)', fill=GRF, stroke=GR, align='left', fs=12)
arrow(d1, d2); arrow(d2, d3)

# ---- layer 2: stage A decision
text(40, 305, 700, 24, '② 簇级开集判定(核心创新,无训练;每一轮都执行)', color=OR)
a1 = box(40, 335, 270, 95, '<b>过分割聚类</b><br>T_adapt 上 k-means<br>K = 5 × |C_known| = 10', fill=ORF, stroke=OR, fs=12)
a2 = box(330, 335, 270, 95, '<b>簇—类分布距离</b><br>能量距离 E(j, c)<br>e_j = min_c E(j, c)', fill=ORF, stroke=OR, fs=12)
a3 = box(620, 335, 270, 95, '<b>目标域自适应阈值</b><br>在 log e_j 上做 Otsu → 阈值 t<br>已知簇(多对一) / 未知簇', fill=ORF, stroke=OR, fs=12)
a4 = box(910, 335, 270, 95, '<b>未知簇合并</b><br>平均连接,在 ρ_s 处切开<br>ρ_s:源域类内二分能量距离最大值<br>→ 未知类数 m 自动确定', fill=ORF, stroke=OR, fs=12)
a5 = box(1200, 335, 280, 95, '<b>输出</b><br>伪标签 ŷ(已知类 / 未知组)<br>置信度 w = 1 − d₁/d₂,阈值 t', fill='#ffffff', stroke=OR, fs=12)
arrow(d3, a1, exit=(0.5, 1), entry=(0.5, 0), pts=[(925, 300), (175, 300)])
arrow(a1, a2); arrow(a2, a3); arrow(a3, a4); arrow(a4, a5)

# ---- layer 3: v3 correction
text(40, 450, 900, 24, '③ 判定引导的伪标签纠正(v3 新增;只在第 1 轮训练前执行)', color=RD)
c1 = box(40, 480, 340, 100, '<b>簇内二分检验</b><br>每个判为已知类 c 的簇做 2-means → 两半 h<br>log E(h, S_c) > t ⇒ h 为可疑<br>(同一能量距离、同一阈值 t,不新增参数)', fill=RDF, stroke=RD, fs=12, align='left')
c2 = box(400, 480, 300, 100, '<b>保护规则</b><br>某已知类的半簇全部可疑时,<br>保留能量距离最小的一半为 c', fill=RDF, stroke=RD, fs=12, align='left')
c3 = box(720, 480, 340, 100, '<b>改判为未知</b><br>可疑半簇与原未知簇一起按 ρ_s 重新合并<br>→ 纠正后的伪标签 ŷ′<br>(不剔除、不排斥,温和处理)', fill=RDF, stroke=RD, fs=12, align='left')
c4 = box(1080, 480, 400, 100, '<b>为什么只在第 1 轮</b><br>第 1 轮被改判窗口中约 50 % 确为未知<br>第 2、3 轮降到 26 % / 13 %,多为误伤<br>(依据 v9.1 诊断)', fill='#ffffff', stroke=RD, fs=12, align='left', dashed=True)
arrow(a5, c1, exit=(0.5, 1), entry=(0.5, 0), pts=[(1340, 445), (210, 445)], color=RD)
arrow(c1, c2, color=RD); arrow(c2, c3, color=RD)

# ---- layer 4: pretraining
text(40, 600, 900, 24, '④ 伪标签对比预训练(3 轮循环;第 2、3 轮不纠正)', color=PU)
s1 = box(40, 630, 300, 105, '<b>样本选择</b><br>目标样本 w ≥ 中位数<br>批:每已知类 32 个源域 + 128 个目标', fill=PUF, stroke=PU, fs=12)
s2 = box(360, 630, 330, 105, '<b>编码器</b><br>MLP 222 → 256 → 128 → 64<br>投影头 64 → 64 → 32<br>Adam 1e-3,每轮 1000 步', fill=PUF, stroke=PU, fs=12)
s3 = box(710, 630, 340, 105, '<b>加权有监督对比损失 SupCon</b><br>源域用真标签,目标用 ŷ′ / ŷ<br>锚点权重 w,温度 τ = 0.1', fill=PUF, stroke=PU, fs=12)
s4 = box(1070, 630, 410, 105, '<b>表示更新</b><br>z → 按域标准化 → 去偏移 → z̃<br>r = L2([L2(x̃), L2(z̃)])<br>在 r 上重新执行 ②,得到新的 ŷ、w', fill=PUF, stroke=PU, fs=12)
arrow(c3, s1, exit=(0.5, 1), entry=(0.5, 0), pts=[(890, 595), (190, 595)], color=PU)
arrow(s1, s2, color=PU); arrow(s2, s3, color=PU); arrow(s3, s4, color=PU)
arrow(s4, a5, exit=(1, 0.3), entry=(1, 0.5), pts=[(1500, 662), (1500, 382)], color=PU, dashed=True)
text(1490, 470, 30, 120, '循环 3 轮', fs=11, color=PU, bold=False, align='center')

# ---- layer 5: inference
text(40, 758, 600, 24, '⑤ 推断', color='#444444')
i1 = box(40, 790, 470, 70, 'T_eval 窗口 → 第 3 轮表示 r → 最近的 k-means 中心<br>继承该簇判定:<b>已知类 c</b> 或 <b>未知类别 j</b>(未知样本按类分开)', fill='#ffffff', stroke='#666666', fs=12)
arrow(s4, i1, exit=(0.5, 1), entry=(0.5, 0), pts=[(1275, 750), (275, 750)], color='#666666')

# ---- layer 6: validation and status
text(560, 758, 900, 24, '⑥ 验证路线与当前状态', color='#444444')
v1 = box(560, 790, 300, 115, '<b>开发集 100 % → 50 %</b><br>v3 H 0.875(v2 0.824,v1 0.785)<br>v3 − v2 +0.051 [+0.026, +0.074]<br>(第 10 组尝试中选出,偏高)', fill=GY, stroke='#888888', fs=12, align='left')
v2 = box(880, 790, 300, 115, '<b>确认集 100 % → 75 %(一次性)</b><br>v3 0.864 / v2 0.863 / v1 0.879<br>v3 − v2 +0.001 [−0.009, +0.014]<br><font color="#b03a2e">未见差异,未通过确认</font>', fill=RDF, stroke=RD, fs=12, align='left')
v3 = box(1200, 790, 280, 115, '<b>下一步</b><br>基线 OVANet / DCC / PLA-CLM(75 %)<br>新对象(齿轮泵 / 柱塞泵):<br>冻结 v3 原样验证一次', fill=GY, stroke='#888888', fs=12, align='left')
arrow(v1, v2); arrow(v2, v3)
box(40, 920, 1440, 50, '<font color="#b03a2e"><b>说明</b>:v3 的创新在"用判定准则纠正自训练伪标签"(标签映射规则),损失函数仍为 SupCon;'
    '目前只在开发集上有提升,论文中作为扩展与分析,待新数据验证后才能作为正式创新点。</font>', fill='#ffffff', stroke=RD, fs=12, dashed=True)

xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net"><diagram name="v3技术路线" id="route">'
       '<mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
       'page="1" pageScale="1" pageWidth="1540" pageHeight="990" math="0" shadow="0"><root><mxCell id="0" />'
       '<mxCell id="1" parent="0" />' + ''.join(cells) + '</root></mxGraphModel></diagram></mxfile>\n')
open('/projects/sandbox/route-v3/v3技术路线.drawio', 'w', encoding='utf-8').write(xml)
print(len(cells), 'cells')
