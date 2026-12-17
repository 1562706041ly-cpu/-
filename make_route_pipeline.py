"""Pure technical route (not by chapter): data -> features -> over-clustering -> threshold decision -> pseudo-label
correction -> contrastive loss -> iteration -> inference. Output: 纯技术路线.drawio + preview_pipeline.png"""
import os
import xml.dom.minidom
from make_route_v4 import Page, mid, preview, BL, BLF, GR, GRF, OR, ORF, PU, PUF, GY, GYF, RD

HERE = os.path.dirname(os.path.abspath(__file__))


def build():
    P = Page('纯技术路线')
    W, H = 1260, 1090
    P.box(20, 8, W - 40, 40, '<b>开放集跨工况故障诊断技术路线</b>', fill='none', stroke='none', fs=20)
    gy, gh = 60, 500
    G = [(20, 380, '① 数据处理与特征构造', BL, '#dbe7f6'), (430, 400, '② 簇级开集判定（阈值判定）', BL, '#dbe7f6'),
         (860, 380, '③ 判定引导的伪标签纠正（仅第 1 轮）', OR, '#fbe3c6')]
    for x, w, t, c, hf in G:
        P.group(x, gy, w, gh, t, c, hdr=hf)

    def col(x, w, items, fill, stroke, dashed_last=False):
        out = []
        for j, s in enumerate(items):
            yy = 112 + j * 68
            b = (x + 20, yy, w - 40, 52)
            out.append((P.box(*b, s, fill=fill, stroke=stroke, fs=12, dashed=(dashed_last and j == len(items) - 1)), b))
            if j:
                P.arrow(out[j - 1][0], out[j][0], p0=mid(out[j - 1][1], 'b'), p1=mid(b, 't'))
        return out

    A = col(20, 380, ['<b>原始振动信号</b>：源域（工况 A，已知类少量标签）<br>目标域（工况 B，无标签，含未知故障）',
                      '<b>分窗</b>：每窗 2048 点；目标域按记录<br>分为 T_adapt（适应）/ T_eval（评估）',
                      '<b>物理先验特征</b>（222 维）<br>阶次谱 · 包络谱 · 时域统计 · ISO 频带',
                      '<b>按域对齐</b>：对数 → 按域标准化 → 去偏移<br>→ L2 归一化，得特征 x<sub>a</sub>',
                      '<b>源域尺度</b> ρ<sub>s</sub> = max<sub>c</sub> E(S<sub>c</sub><sup>(0)</sup>, S<sub>c</sub><sup>(1)</sup>)<br>（已知类 2-means 二分，供合并 / 复核使用）'],
            BLF, BL, dashed_last=True)
    B = col(430, 400, ['<b>过分割聚类</b>：T_adapt 上 k-means<br>K = 5 × 已知类数 = 10',
                       '<b>簇—类能量距离</b><br>E(j, c) = 2E‖X−Y‖ − E‖X−X′‖ − E‖Y−Y′‖',
                       '<b>开集分数</b>：e<sub>j</sub> = min<sub>c</sub> E(j, c)<br>（簇 j 离最近已知类的分布距离）',
                       '<b>目标域 Otsu 阈值 t</b>：对 10 个 log e<sub>j</sub><br>最大化类间方差 ω<sub>0</sub>ω<sub>1</sub>(μ<sub>0</sub>−μ<sub>1</sub>)<sup>2</sup>',
                       '<b>阈值判定</b>：log e<sub>j</sub> ≤ t → 已知类 c<sup>*</sup><br>log e<sub>j</sub> > t → 未知；未知簇按 ρ<sub>s</sub> 合并',
                       '<b>输出</b>：伪标签 y（已知类或未知组）<br>置信度 w = 1 − d<sub>1</sub> / d<sub>2</sub>'], BLF, BL)
    C = col(860, 380, ['<b>簇内二分检验</b>：已知簇 2-means 分两半 h<br>log E(h, S<sub>c</sub>) > t → 可疑',
                       '<b>整簇复核</b>：锚簇 j<sup>*</sup> = argmin E(j, S<sub>c</sub>)<br>E(j, j<sup>*</sup>) > ρ<sub>s</sub> → 整簇可疑',
                       '<b>保护规则</b>：每个已知类至少保留一个单元',
                       '<b>改判为未知</b>：可疑单元与原未知簇<br>按 ρ<sub>s</sub> 重新合并',
                       '<b>输出纠正后伪标签</b> y′<br>（第 2、3 轮直接使用 y）'], ORF, OR)
    # links between top groups
    P.arrow(A[3][0], B[0][0], 'xa', exit=(1, 0.5), entry=(0, 0.6), p0=mid(A[3][1], 'r'),
            p1=(450, B[0][1][1] + 31), pts=[(440, A[3][1][1] + 26), (440, B[0][1][1] + 31)])
    P.arrow(B[5][0], C[0][0], 'y、t', exit=(1, 0.5), entry=(0, 0.5), p0=mid(B[5][1], 'r'), p1=mid(C[0][1], 'l'),
            pts=[(845, B[5][1][1] + 26), (845, C[0][1][1] + 26)])

    # ---- contrastive learning (right to left)
    dy, dh = 590, 320
    P.group(20, dy, W - 40, dh, '④ 伪标签对比学习（损失函数）', GR, hdr='#d3ecd8')
    by, bh = 650, 120
    S = (1030, by, 200, bh)
    E = (830, by, 185, bh)
    Lb = (345, 640, 470, 255)
    R = (195, by, 140, bh)
    T = (40, by, 140, bh)
    s = P.box(*S, '<b>训练样本</b><br>每批：每个已知类 32 个<br>源域有标签窗口<br>+ 128 个目标窗口<br>（w ≥ 中位数）', fill=GRF, stroke=GR, fs=12)
    e = P.box(*E, '<b>编码器 f</b><br>MLP 222→256→128→64<br><b>投影头 g</b> 64→64→32<br>Adam，lr 1e-3<br>每轮 1000 步', fill=GRF, stroke=GR, fs=12)
    L = P.box(*Lb, '<b>损失函数：加权有监督对比损失（SupCon）</b><br><br>'
              'ℓ<sub>i</sub> = −(1/|P(i)|) Σ<sub>p∈P(i)</sub> log [ exp(h<sub>i</sub>·h<sub>p</sub>/τ) / Σ<sub>k≠i</sub> exp(h<sub>i</sub>·h<sub>k</sub>/τ) ]<br><br>'
              'L = Σ<sub>i</sub> a<sub>i</sub> ℓ<sub>i</sub> / Σ<sub>i</sub> a<sub>i</sub><br><br>'
              '· h = g(f(x)) / ‖g(f(x))‖，温度 τ = 0.1<br>'
              '· P(i)：批内与 i 同标签的样本<br>  （源域真标签，目标域伪标签，未知组为独立类）<br>'
              '· 锚点权重 a<sub>i</sub>：源域 1，目标域置信度 w<sub>i</sub><br>'
              '· 源域 c 类与目标伪标签 c 互为正样本 → 类条件跨域对齐',
              fill='#ffffff', stroke=RD, fs=12, align='left', sw=1.8)
    r = P.box(*R, '<b>表示更新</b><br>z = f(x) 按域对齐<br>得 z<sub>a</sub><br>r = L2([x<sub>a</sub>, z<sub>a</sub>])', fill=GRF, stroke=GR, fs=12)
    t = P.box(*T, '<b>迭代判断</b><br>轮数 < 3 ?', fill='#fff8d6', stroke=OR, fs=12)
    P.arrow(C[4][0], s, 'y′', color=OR, exit=(0.5, 1), entry=(0.5, 0), p0=mid(C[4][1], 'b'), p1=mid(S, 't'),
            pts=[(mid(C[4][1], 'b')[0], 615), (mid(S, 't')[0], 615)])
    P.arrow(s, e, p0=mid(S, 'l'), p1=mid(E, 'r'))
    ly = by + bh / 2
    P.arrow(e, L, '', exit=(0, 0.5), entry=(1, (ly - Lb[1]) / Lb[3]), p0=mid(E, 'l'), p1=(Lb[0] + Lb[2], ly))
    P.arrow(L, r, exit=(0, (ly - Lb[1]) / Lb[3]), entry=(1, 0.5), p0=(Lb[0], ly), p1=mid(R, 'r'))
    P.arrow(r, t, p0=mid(R, 'l'), p1=mid(T, 'r'))
    # loop back to clustering (rounds 2-3)
    P.arrow(t, B[0][0], '是：在 r 上重新聚类与判定', color=GR, dashed=True, exit=(0.5, 0), entry=(0, 0.3),
            p0=mid(T, 't'), p1=(450, B[0][1][1] + 16), pts=[(mid(T, 't')[0], 575), (418, 575), (418, B[0][1][1] + 16)])

    # ---- inference
    ey = 930
    P.group(20, ey, W - 40, 140, '⑤ 推断与评估', PU, hdr='#e9dcf5')
    ew = (W - 80 - 2 * 40) / 3
    eb = []
    for k, txt in enumerate(['<b>推断</b>：T_eval 窗口归到第 3 轮的最近簇中心，继承该簇判定',
                             '<b>输出</b>：已知类 c，或未知类别 j（未知样本按类分开）',
                             '<b>评价</b>：已知准确率 · 未知召回 · H · 未知聚类准确率 · NMI']):
        b = (40 + k * (ew + 40), ey + 55, ew, 65)
        eb.append((P.box(*b, txt, fill=PUF, stroke=PU, fs=12), b))
        if k:
            P.arrow(eb[k - 1][0], eb[k][0], p0=mid(eb[k - 1][1], 'r'), p1=mid(b, 'l'))
    P.arrow(t, eb[0][0], '否', color=PU, exit=(0.5, 1), entry=(0.15, 0), p0=mid(T, 'b'), p1=(mid(T, 'b')[0], ey + 55))
    return P, W, H


if __name__ == '__main__':
    P, W, H = build()
    xml_s = '<mxfile host="app.diagrams.net" type="device">' + P.xml(W, H) + '</mxfile>'
    xml.dom.minidom.parseString(xml_s.encode())
    open(os.path.join(HERE, '纯技术路线.drawio'), 'w', encoding='utf-8').write(xml_s)
    preview(P, W, H, os.path.join(HERE, 'preview_pipeline.png'))
    print('ok', len(P.cells))
