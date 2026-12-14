"""Two editable draw.io figures for the thesis:
  fig1_方法框架.drawio      method architecture (paper style: cylinders, trapezoid encoders, feature vectors, loss boxes)
  fig2_数据划分与结果.drawio  (a) data split, (b) results bar chart (bars are plain rectangles, heights proportional to values)
Open at app.diagrams.net -> File -> Open from -> Device."""
from xml.sax.saxutils import escape

FONT = 'fontFamily=Times New Roman;'


class Fig:
    def __init__(self):
        self.cells, self.n = [], 1

    def _id(self):
        self.n += 1
        return f'c{self.n}'

    def v(self, x, y, w, h, value='', style=''):
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" value="{escape(value, {chr(34): "&quot;"})}" style="html=1;whiteSpace=wrap;{FONT}{style}" '
                          f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>')
        return i

    def e(self, a, b, value='', style='', pts=None, exit=None, entry=None):
        i = self._id()
        st = f'html=1;{FONT}endArrow=block;endFill=1;strokeWidth=2;fontSize=13;' + style
        if exit:
            st += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
        if entry:
            st += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
        g = '<mxGeometry relative="1" as="geometry">'
        if pts:
            g += '<Array as="points">' + ''.join(f'<mxPoint x="{px}" y="{py}" />' for px, py in pts) + '</Array>'
        g += '</mxGeometry>'
        self.cells.append(f'<mxCell id="{i}" value="{escape(value)}" style="{st}" edge="1" parent="1" source="{a}" target="{b}">{g}</mxCell>')
        return i

    def line(self, x1, y1, x2, y2, style=''):
        """free line between two points (no source / target)"""
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" value="" style="html=1;endArrow=none;strokeWidth=1.5;{style}" edge="1" parent="1">'
                          f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x1}" y="{y1}" as="sourcePoint" />'
                          f'<mxPoint x="{x2}" y="{y2}" as="targetPoint" /></mxGeometry></mxCell>')
        return i

    def save(self, path, w, h, name):
        xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="app.diagrams.net">'
               f'<diagram name="{name}" id="d1"><mxGraphModel dx="1400" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" '
               f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{w}" pageHeight="{h}" math="0" shadow="0">'
               '<root><mxCell id="0" /><mxCell id="1" parent="0" />' + ''.join(self.cells) + '</root></mxGraphModel></diagram></mxfile>\n')
        open(path, 'w', encoding='utf-8').write(xml)


TXT = 'text;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;'
CYL = 'shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=12;fontStyle=1;fontSize=14;'
TRAP = 'shape=trapezoid;perimeter=trapezoidPerimeter;fixedSize=1;size=28;direction=south;fontStyle=1;fontSize=14;'
BOX = 'rounded=1;arcSize=12;fontStyle=1;fontSize=14;'
LOSS = 'shape=hexagon;perimeter=hexagonPerimeter2;fixedSize=1;size=14;fillColor=#f2dede;strokeColor=#b85450;fontStyle=1;fontSize=14;'
GRN, GRN_S = '#d5e8d4', '#82b366'
ORG, ORG_S = '#ffe6cc', '#d79b00'
YEL, YEL_S = '#fff2cc', '#d6b656'
BLU, BLU_S = '#dae8fc', '#6c8ebf'
PUR, PUR_S = '#e1d5e7', '#9673a6'
PNK, PNK_S = '#f8cecc', '#b85450'


def vec(F, x, y, fill, stroke, n=4, s=22, label='', lab_color='#000000'):
    """feature vector drawn as a column of n squares; returns the id of the middle square (for arrows)."""
    ids = [F.v(x, y + k * s, s, s, '', f'fillColor={fill};strokeColor={stroke};') for k in range(n)]
    if label:
        F.v(x - 30, y + n * s + 2, s + 60, 22, label, TXT + f'fontSize=15;fontStyle=1;fontColor={lab_color};')
    return ids


# =============================================================================== figure 1: architecture
F = Fig()
F.v(40, 10, 1360, 30, 'Pseudo-label Contrastive Pretraining + Cluster-level Open-set Decision (cross-speed)', TXT + 'fontSize=18;fontStyle=1;')

# data
src = F.v(40, 80, 120, 90, 'Source Data<br><span style="font-weight:normal;font-size:12px">100 % speed<br>labelled, 2 known</span>',
          CYL + f'fillColor={GRN};strokeColor={GRN_S};')
tgt = F.v(40, 300, 120, 90, 'Target Data<br><span style="font-weight:normal;font-size:12px">50 % speed<br>T<sub>adapt</sub>, unlabelled</span>',
          CYL + f'fillColor={ORG};strokeColor={ORG_S};')

# handcrafted feature extractor (shared)
hf1 = F.v(230, 70, 120, 110, 'Handcrafted<br>Feature<br>Extractor', TRAP + f'fillColor={YEL};strokeColor={YEL_S};')
hf2 = F.v(230, 290, 120, 110, 'Handcrafted<br>Feature<br>Extractor', TRAP + f'fillColor={YEL};strokeColor={YEL_S};')
F.e(src, hf1, 'X<sub>s</sub>', f'strokeColor={GRN_S};fontColor=#5a8f3c;fontStyle=1;fontSize=16;labelBackgroundColor=none;verticalAlign=bottom;')
F.e(tgt, hf2, 'X<sub>t</sub>', f'strokeColor={ORG_S};fontColor=#c0392b;fontStyle=1;fontSize=16;labelBackgroundColor=none;verticalAlign=bottom;')
F.v(300, 205, 110, 70, '222 features<br>(order / envelope /<br>ISO bands)<br>shared, no training', TXT + 'fontSize=11;fontColor=#555555;align=left;')
F.line(290, 185, 290, 285, 'strokeColor=#d6b656;dashed=1;endArrow=block;startArrow=block;endFill=1;startFill=1;')

# domain-wise alignment
al1 = F.v(390, 95, 110, 60, 'Domain-wise<br>Alignment', BOX + f'fillColor={BLU};strokeColor={BLU_S};fontSize=13;')
al2 = F.v(390, 315, 110, 60, 'Domain-wise<br>Alignment', BOX + f'fillColor={BLU};strokeColor={BLU_S};fontSize=13;')
F.e(hf1, al1, '', f'strokeColor={GRN_S};')
F.e(hf2, al2, '', f'strokeColor={ORG_S};')
F.v(370, 160, 150, 40, 'log → standardise per domain<br>→ de-shift → L2', TXT + 'fontSize=11;fontColor=#555555;')

# feature vectors x~
xs = vec(F, 530, 81, GRN, GRN_S, label='x̃<sub>s</sub>', lab_color='#5a8f3c')
xt = vec(F, 530, 301, ORG, ORG_S, label='x̃<sub>t</sub>', lab_color='#c0392b')
F.e(al1, xs[1], '', f'strokeColor={GRN_S};', entry=(0, 1))
F.e(al2, xt[1], '', f'strokeColor={ORG_S};', entry=(0, 1))

# ---------------- Stage I container
F.v(600, 55, 470, 395, '', f'rounded=1;arcSize=4;fillColor=#f4faf4;strokeColor={GRN_S};dashed=1;strokeWidth=2;')
F.v(610, 60, 440, 24, 'Stage I: Pseudo-label Contrastive Pretraining', TXT + 'align=left;fontSize=15;fontStyle=1;fontColor=#3f7f3f;')
enc1 = F.v(630, 95, 110, 100, 'MLP<br>Encoder<br>f<sub>θ</sub>', TRAP + f'fillColor={YEL};strokeColor={YEL_S};')
enc2 = F.v(630, 300, 110, 100, 'MLP<br>Encoder<br>f<sub>θ</sub>', TRAP + f'fillColor={YEL};strokeColor={YEL_S};')
F.line(685, 200, 685, 295, 'strokeColor=#6c8ebf;dashed=1;endArrow=block;startArrow=block;endFill=1;startFill=1;')
F.v(692, 235, 110, 24, 'Shared weights', TXT + 'fontSize=12;align=left;')
F.e(xs[1], enc1, '', f'strokeColor={GRN_S};', exit=(1, 1))
F.e(xt[1], enc2, '', f'strokeColor={ORG_S};', exit=(1, 1))
zs = vec(F, 770, 101, GRN, GRN_S, n=3, label='z<sub>s</sub>', lab_color='#5a8f3c')
zt = vec(F, 770, 316, ORG, ORG_S, n=3, label='z<sub>t</sub>', lab_color='#c0392b')
F.e(enc1, zs[1], '', f'strokeColor={GRN_S};')
F.e(enc2, zt[1], '', f'strokeColor={ORG_S};')
proj = F.v(830, 205, 100, 60, 'Projection<br>Head g', BOX + f'fillColor={PUR};strokeColor={PUR_S};')
F.e(zs[1], proj, '', f'strokeColor={GRN_S};', exit=(1, 0.5), entry=(0.3, 0), pts=[(860, 134)])
F.e(zt[1], proj, '', f'strokeColor={ORG_S};', exit=(1, 0.5), entry=(0.3, 1), pts=[(860, 349)])
sc = F.v(950, 205, 110, 60, 'Weighted<br>SupCon Loss', LOSS + 'fontSize=13;')
F.e(proj, sc, '', 'strokeColor=#9673a6;')
F.v(930, 95, 135, 90, 'positives: same label<br>source: true label y<sub>s</sub><br>target: pseudo-label ŷ<sub>t</sub><br>anchor weight w<sub>t</sub><br>τ = 0.1', TXT + 'fontSize=11;align=left;fontColor=#555555;')
F.v(835, 375, 200, 40, 'only target windows with<br>w<sub>t</sub> ≥ median are used', TXT + 'fontSize=11;align=left;fontColor=#555555;')

# ---------------- concat
cat = F.v(1100, 230, 90, 70, 'Concat<br>r = [x̃, z̃]', BOX + f'fillColor={BLU};strokeColor={BLU_S};fontSize=13;')
F.e(zt[1], cat, '', f'strokeColor={ORG_S};', exit=(1, 0.5), entry=(0, 0.75))
F.e(xt[3], cat, 'x̃<sub>t</sub>', f'strokeColor={ORG_S};dashed=1;fontSize=12;labelBackgroundColor=#ffffff;', exit=(0.5, 1), entry=(0.5, 1),
    pts=[(541, 430), (1145, 430)])

# ---------------- Stage II container
F.v(40, 470, 1360, 330, '', f'rounded=1;arcSize=4;fillColor=#fdf7f0;strokeColor={ORG_S};dashed=1;strokeWidth=2;')
tev = F.v(40, 560, 120, 90, 'Target Data<br><span style="font-weight:normal;font-size:12px">50 % speed<br>T<sub>eval</sub></span>',
          CYL + f'fillColor={ORG};strokeColor={ORG_S};dashed=1;')
F.v(50, 475, 700, 24, 'Stage II: Cluster-level Open-set Decision (no training)', TXT + 'align=left;fontSize=15;fontStyle=1;fontColor=#b36b00;')
km = F.v(220, 515, 170, 80, 'k-means on T<sub>adapt</sub><br><span style="font-weight:normal">K = 5 × |C<sub>known</sub>| = 10<br>(over-clustering)</span>', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;')
ed = F.v(410, 512, 190, 86, 'Energy distance<br><span style="font-weight:normal">E(j, c): cluster j vs<br>source class c<br>e<sub>j</sub> = min<sub>c</sub> E(j, c)</span>', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;')
ot = F.v(620, 512, 200, 86, 'Otsu on log e<sub>j</sub><br><span style="font-weight:normal;font-size:12px">threshold from target clusters<br>only (no source calibration)<br>→ known / unknown</span>', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;')
mg = F.v(840, 512, 200, 86, 'Unknown-cluster Merging<br><span style="font-weight:normal">average link, cut at ρ<sub>s</sub><br>→ number of unknown<br>classes m (not given)</span>', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;')
pl = F.v(1060, 506, 175, 98, 'Pseudo-labels ŷ<sub>t</sub><br><span style="font-weight:normal;font-size:12px">w<sub>t</sub> = 1 − d<sub>1</sub>/d<sub>2</sub><br>d<sub>1</sub>, d<sub>2</sub>: distance to nearest<br>and 2nd nearest centre</span>', BOX + f'fillColor={ORG};strokeColor={ORG_S};')
F.e(cat, km, 'r', 'strokeColor=#d79b00;fontSize=14;fontStyle=1;labelBackgroundColor=#fdf7f0;', exit=(0.5, 1), entry=(0.5, 0),
    pts=[(1145, 455), (305, 455)])
F.e(km, ed, '', 'strokeColor=#d79b00;')
F.e(ed, ot, '', 'strokeColor=#d79b00;')
F.e(ot, mg, '', 'strokeColor=#d79b00;')
F.e(mg, pl, '', 'strokeColor=#d79b00;')
F.e(pl, sc, 'ŷ<sub>t</sub>, w<sub>t</sub>  (3 rounds)', 'strokeColor=#c0392b;dashed=1;fontSize=13;fontColor=#c0392b;labelBackgroundColor=#ffffff;',
    exit=(1, 0.5), entry=(0.5, 0), pts=[(1260, 555), (1260, 198), (1005, 198)])
F.v(1262, 320, 150, 80, 'loop (3 rounds):<br>round 0: decision on x̃ → ŷ, w<br>train encoder 1000 steps<br>→ new r → decision again', TXT + 'fontSize=11;fontColor=#c0392b;')


# quantity sources (Stage II)
F.v(400, 600, 210, 40, 'source: labelled source windows of<br>each known class (energy, ≤ 300 / cluster)', TXT + 'fontSize=10;fontColor=#555555;')
F.v(830, 600, 220, 40, 'ρ<sub>s</sub> = max<sub>c</sub> E(2-means halves of source class c)<br>= largest within-class spread (source only)', TXT + 'fontSize=10;fontColor=#555555;')

# inference
nn = F.v(230, 680, 200, 60, 'Nearest cluster centre<br><span style="font-weight:normal">(final round, on r)</span>', BOX + 'fillColor=#ffffff;strokeColor=#666666;')
F.e(tev, nn, 'X<sub>eval</sub>', 'strokeColor=#d79b00;fontSize=14;fontStyle=1;labelBackgroundColor=#fdf7f0;verticalAlign=bottom;')
kn = F.v(520, 640, 170, 50, '"Known class c"', BOX + 'fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=15;fontColor=#1f4e79;')
uk = F.v(520, 720, 170, 50, '"Unknown class j"', BOX + 'fillColor=#fff2cc;strokeColor=#d6b656;fontSize=15;fontColor=#b8860b;')
F.e(nn, kn, '', 'strokeColor=#333333;', exit=(1, 0.5))
F.e(nn, uk, '', 'strokeColor=#333333;', exit=(1, 0.5))
F.v(710, 645, 375, 120, 'Output: each target window is either assigned to a known class<br>or to one of m unknown classes (m is not given in advance;<br>unknown samples are separated by class)', TXT + 'fontSize=12;align=left;')

# legend
F.v(1100, 640, 290, 140, '', 'rounded=0;fillColor=#ffffff;strokeColor=#000000;')
F.v(1110, 650, 40, 24, '', TRAP + f'fillColor={YEL};strokeColor={YEL_S};size=8;')
F.v(1155, 650, 230, 24, '= feature extractor / encoder', TXT + 'align=left;fontSize=12;')
F.v(1110, 682, 40, 24, '', LOSS + 'size=6;')
F.v(1155, 682, 230, 24, '= training loss (Stage I only)', TXT + 'align=left;fontSize=12;')
F.v(1110, 714, 40, 24, '', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;')
F.v(1155, 714, 230, 24, '= decision step (no parameters)', TXT + 'align=left;fontSize=12;')
F.v(1110, 746, 40, 24, '', 'fillColor=#ffffff;strokeColor=#c0392b;dashed=1;rounded=0;')
F.v(1155, 746, 230, 24, '= pseudo-label feedback', TXT + 'align=left;fontSize=12;')

F.v(40, 815, 1360, 50, '图X 本文方法的整体框架。X<sub>s</sub>、X<sub>t</sub> 分别为源域与目标域窗口;x̃ 为对齐后的手工特征;z 为编码器特征;'
    'r 为拼接表示;ŷ<sub>t</sub>、w<sub>t</sub> 为簇级判定给出的伪标签与置信度。', TXT + 'fontSize=13;align=left;fontFamily=SimSun;')
F.save('/projects/sandbox/fig-drawio-v1/fig1_方法框架.drawio', 1440, 880, '方法框架')

# =============================================================================== figure 2: data split + results
G = Fig()
G.v(30, 10, 1380, 30, '(a) Data split (Bruinsma centrifugal pump, cross-speed)', TXT + 'fontSize=17;fontStyle=1;align=left;')

s100 = G.v(40, 60, 170, 110, 'Source domain<br>100 % speed<br><span style="font-weight:normal;font-size:12px">2080–2240 windows<br>68–73 records</span>', CYL + f'fillColor={GRN};strokeColor={GRN_S};')
s50 = G.v(40, 210, 170, 110, 'Target domain<br>50 % speed<br><span style="font-weight:normal;font-size:12px">2080–2240 windows<br>64–68 records</span>', CYL + f'fillColor={ORG};strokeColor={ORG_S};')
s75 = G.v(40, 360, 170, 100, '75 % speed<br><span style="font-weight:normal;font-size:12px">sealed for one-time<br>confirmation</span>', CYL + 'fillColor=#eeeeee;strokeColor=#999999;dashed=1;')

lab = G.v(270, 60, 230, 50, 'Labelled: 40–48 windows / known class', BOX + f'fillColor=#ffffff;strokeColor={GRN_S};fontSize=13;')
unl = G.v(270, 120, 230, 50, 'Rest: unlabelled (not used by Ours)', BOX + 'fillColor=#ffffff;strokeColor=#999999;fontSize=13;fontStyle=0;')
G.e(s100, lab, '', f'strokeColor={GRN_S};', exit=(1, 0.3))
G.e(s100, unl, '', 'strokeColor=#999999;', exit=(1, 0.7))
pa = G.v(270, 205, 230, 50, 'Part A (≈ 60 % of records)', BOX + f'fillColor={ORG};strokeColor={ORG_S};fontSize=13;')
pb = G.v(270, 270, 230, 50, 'Part B (≈ 40 % of records)', BOX + f'fillColor={ORG};strokeColor={ORG_S};fontSize=13;')
G.e(s50, pa, '', f'strokeColor={ORG_S};', exit=(1, 0.3))
G.e(s50, pb, '', f'strokeColor={ORG_S};', exit=(1, 0.7))
G.v(270, 330, 260, 60, 'split by record (60 s measurement):<br>windows of one record never appear<br>in both parts', TXT + 'fontSize=12;align=left;fontColor=#555555;')

fa = G.v(560, 190, 250, 70, 'fold a: A = T<sub>adapt</sub> (adaptation)<br>B = T<sub>eval</sub> (evaluation only)', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;fontSize=13;fontStyle=0;')
fb = G.v(560, 270, 250, 70, 'fold b: B = T<sub>adapt</sub><br>A = T<sub>eval</sub>', BOX + 'fillColor=#ffffff;strokeColor=#d79b00;fontSize=13;fontStyle=0;')
G.e(pa, fa, '', 'strokeColor=#d79b00;')
G.e(pb, fb, '', 'strokeColor=#d79b00;')

# class table
tb = ('<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:13px;width:100%">'
      '<tr style="background:#f0f0f0"><th>Combo</th><th>Known classes (source labelled)</th><th>Unknown classes (target only)</th></tr>'
      '<tr><td><b>C1</b></td><td>healthy, motor bearing outer race (BPFO)</td><td>impeller, pump bearing, soft foot</td></tr>'
      '<tr><td><b>C2</b></td><td>healthy, motor bearing inner race (BPFI)</td><td>impeller, pump bearing, motor BPFO</td></tr>'
      '<tr><td><b>C3</b></td><td>healthy, soft foot</td><td>impeller, pump bearing, motor BPFI</td></tr></table>')
G.v(860, 60, 540, 150, tb, 'text;align=left;verticalAlign=top;strokeColor=none;fillColor=none;fontSize=13;')
G.v(860, 220, 540, 120, '• 3 combos × 2 folds = 6 splits; each run repeated with 3 seeds (0, 1, 2)<br>'
    '• input: 4-channel windows, 2048 points<br>'
    '• T<sub>eval</sub> is never used for training, clustering or thresholds<br>'
    '• no hyperparameter is tuned on target labels; every run registered beforehand',
    TXT + 'fontSize=13;align=left;verticalAlign=top;')
G.line(30, 480, 1410, 480, 'strokeColor=#bbbbbb;dashed=1;')

# ---------------- (b) results bar chart
G.v(30, 495, 1380, 30, '(b) Results on T<sub>eval</sub> (100 % → 50 %, mean of 6 splits × 3 seeds)', TXT + 'fontSize=17;fontStyle=1;align=left;')
meth = [('Ours', 0.801, 0.605), ('Ours w/o<br>pretraining', 0.780, 0.558), ('PLA-CLM', 0.287, 0.374), ('OVANet', 0.233, 0.155),
        ('DCC', 0.193, 0.127), ('MFCL', 0.139, 0.522), ('DANN+thr', 0.131, 0.040), ('OSBP', 0.074, 0.044), ("E0′", 0.006, 0.697)]
x0, y0, H, gw, bw = 120, 860, 290, 88, 30          # axis origin, plot height, group width, bar width
G.line(x0, y0, x0 + gw * len(meth) + 20, y0, 'strokeColor=#000000;')
G.line(x0, y0, x0, y0 - H - 10, 'strokeColor=#000000;')
for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
    yy = y0 - t * H
    G.line(x0 - 5, yy, x0, yy, 'strokeColor=#000000;')
    if t > 0:
        G.line(x0, yy, x0 + gw * len(meth) + 20, yy, 'strokeColor=#e0e0e0;')
    G.v(x0 - 45, yy - 10, 38, 20, f'{t:.1f}', TXT + 'fontSize=12;align=right;')
G.v(40, y0 - H / 2 - 60, 30, 120, 'Score', TXT + 'fontSize=14;fontStyle=1;horizontal=0;')
for k, (name, h, c) in enumerate(meth):
    gx = x0 + 20 + k * gw
    ours = k < 2
    hc = '#c0392b' if ours else '#6c8ebf'
    G.v(gx, y0 - h * H, bw, max(h * H, 1), '', f'fillColor={hc};strokeColor=none;')
    G.v(gx + bw, y0 - c * H, bw, max(c * H, 1), '', f'fillColor={"#f1948a" if ours else "#b7cce8"};strokeColor=none;')
    G.v(gx - 10, y0 - h * H - 20, bw + 20, 18, f'{h:.3f}', TXT + 'fontSize=11;fontStyle=1;')
    G.v(gx + bw - 10, y0 - c * H - 20, bw + 20, 18, f'{c:.3f}', TXT + 'fontSize=11;')
    G.v(gx - 20, y0 + 5, 2 * bw + 40, 36, name, TXT + 'fontSize=13;' + ('fontStyle=1;' if ours else ''))
# legend
lx = x0 + gw * len(meth) + 30
G.v(lx, 560, 20, 14, '', 'fillColor=#c0392b;strokeColor=none;')
G.v(lx + 26, 555, 175, 24, 'H (harmonic mean of known acc.<br>and unknown recall)', TXT + 'fontSize=12;align=left;')
G.v(lx, 600, 20, 14, '', 'fillColor=#f1948a;strokeColor=none;')
G.v(lx + 26, 595, 220, 24, 'unknown clustering accuracy', TXT + 'fontSize=12;align=left;')
G.v(lx, 625, 20, 14, '', 'fillColor=#6c8ebf;strokeColor=none;')
G.v(lx + 26, 620, 220, 24, 'baselines (same two metrics)', TXT + 'fontSize=12;align=left;')
G.v(lx, 660, 195, 200, '• Ours vs each baseline: H higher in 17–18 of 18 paired runs, 95 % CI lower bound > 0<br>'
    '• E0′ rejects almost every window (known acc. 0.003), so its clustering accuracy is not comparable<br>'
    '• baselines were given the true number of unknown classes (k = 3)', TXT + 'fontSize=11;align=left;verticalAlign=top;')

# ---------------- (c) K sensitivity (Ours w/o pretraining, H, mean of 18 runs)
kx0, ky0, kH, kw = 1200, 860, 200, 34
G.v(kx0 - 40, 540, 300, 24, '(c) Sensitivity to K (H, w/o pretraining)', TXT + 'fontSize=13;fontStyle=1;align=left;')
G.line(kx0, ky0, kx0 + 6 * kw + 10, ky0, 'strokeColor=#000000;')
G.line(kx0, ky0, kx0, ky0 - kH - 10, 'strokeColor=#000000;')
for t in (0, 0.5, 1.0):
    yy = ky0 - t * kH
    G.v(kx0 - 36, yy - 9, 30, 18, f'{t:.1f}', TXT + 'fontSize=11;align=right;')
for k, (K, h) in enumerate([(6, 0.652), (8, 0.785), (10, 0.780), (12, 0.689), (15, 0.723), (20, 0.752)]):
    gx = kx0 + 8 + k * kw
    G.v(gx, ky0 - h * kH, kw - 10, h * kH, '', f'fillColor={"#c0392b" if K == 10 else "#f1948a"};strokeColor=none;')
    G.v(gx - 6, ky0 - h * kH - 18, kw + 2, 16, f'{h:.2f}', TXT + 'fontSize=10;')
    G.v(gx - 6, ky0 + 3, kw + 2, 18, str(K), TXT + 'fontSize=11;')
G.v(kx0, ky0 + 20, 220, 18, 'K (used: K = 5 × |C_known| = 10)', TXT + 'fontSize=11;')
G.line(kx0, ky0 - 0.287 * kH, kx0 + 6 * kw + 10, ky0 - 0.287 * kH, 'strokeColor=#6c8ebf;dashed=1;')
G.v(kx0 + 6 * kw + 12, ky0 - 0.287 * kH - 9, 90, 18, 'best baseline 0.287', TXT + 'fontSize=10;align=left;fontColor=#6c8ebf;')
G.v(30, 915, 1380, 40, '图Y (a) 跨转速数据划分;(b) 各方法在 T<sub>eval</sub> 上的 H 与未知聚类准确率;(c) 聚类数 K 的敏感性。', TXT + 'fontSize=13;align=left;fontFamily=SimSun;')
G.save('/projects/sandbox/fig-drawio-v1/fig2_数据划分与结果.drawio', 1520, 960, '数据划分与结果')
print('ok')
