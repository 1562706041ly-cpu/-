# 登记 a2-gear（冻结）：A2（无标签表示选择）——离心泵 + 电机开发，齿轮箱 M 级一次性确认

写定：2026-12-21，诊断（`diag_a2.py`、`diag_a2.json`）之后、齿轮箱 M 级任何振动数据被读之前。草案经用户回复"同意"后冻结（2026-12-22），正文未改，第 5 节为冻结时补充的实现细节。

## 1. 诊断（开发数据：离心泵 36 个运行 + 电机 36 个运行，都已见过）
对 v2 判为未知的窗口，分别在手工表示（hand = v2 的 [x̃, z̃_MLP]）和拼接表示（cat = PLcat 的 [x̃, z̃_CNN]）中重新分组（= run_a.regroup）。
试过 5 个无标签指标（全部报告，按"挑最好"的方式选出，所以必须在新数据上确认）：

| 指标（cat 相对 hand） | 离心泵：与真实增益符号一致 | 电机 | 合并 Spearman | 按指标选择后的未知聚类准确率（合并） |
|---|---|---|---|---|
| **未知组数更少** | 0.92 | 0.78（不一致的几乎都是组数相同） | **+0.91** | **0.730**（理想上限 0.731） |
| 重抽样稳定性 ARI | 0.11 | 0.50 | −0.23 | 0.649 |
| 轮廓系数 | 0.03 | 0.50 | −0.46 | 0.648 |
| 组间能量距离 / ρs | 0.03 | 0.53 | −0.45 | 0.646 |
| 源域 5-NN 准确率 | 0.06 | 0.39 | −0.52 | 0.649 |

- 只用 hand：0.649；只用 cat：0.707。
- 分数据集：离心泵 A2 0.768（cat 0.769，hand 0.606）；电机 A2 0.692（hand 0.692，cat 0.646）。A2 在两份数据上都接近较好的那一种。
- 没有出现某种表示把未知样本合成 1 组的情况（组数最少为 2）。
- 解释：ρs 在每种表示里按源域同一类内部的离散程度量出，相当于给两种表示一个共同的"一类有多大"的尺子。用这把尺子合并后组数更少，说明该表示里未知簇的分布更符合"类"的尺度，不那么碎。稳定性、轮廓系数等几何指标偏向手工表示（它本身簇间距离大），所以失效。

## 2. 方法 A2（冻结后不改）
1. v2 照常运行，已知 / 未知判定、H 不变。
2. 训练 PLcat（cnn-enc 冻结流程），得到 cat 表示。
3. 在 hand 和 cat 中分别按 run_a.regroup 对 v2 判为未知的窗口分组，得到组数 g_hand、g_cat（在 T_adapt 上数）。
4. g_cat < g_hand → 用 cat 的分组；否则（含相等）→ 用 hand 的分组（= v2）。
5. 不用任何目标标签；没有新参数。

## 3. 确认数据：MCC5 齿轮箱 M 级（振动列从未读过）
- 7 类：health + gear_pitting_M、gear_wear_M、teeth_crack_M、teeth_break_M、teeth_break_and_bearing_inner_M、teeth_break_and_bearing_outer_M。提取 = 冻结的 extract_mcc5.py（包 code-mcc5m-extract）。
- 6 个划分：已知 = health + 第 i 个 M 级故障；未知 = 其余 5 个中由 `np.random.default_rng([20261222, i])` 无放回抽 3 个。
- 源域 3000 rpm；目标 1000 rpm、2000 rpm（封存）。其余（10 % 标签、记录交替分 T_adapt / T_eval、去冗余只用源域、K = 10、CNN 输入 6 × 2048）与 mcc5-v1 / ac-motor 相同。
- 局限（论文写明）：同一台齿轮箱、同样转速，health 类以前用过。

## 4. 运行与判定（只运行一次）
- 2 个目标 × 6 个划分；种子 0–2：v1、v2、A-cat、A2；种子 3–9：v1、v2。沙箱约 1–1.5 小时。
- **主判定**：未知聚类准确率 A2 − v2（种子 0–2 平均，12 个单元，自助 95 %）下限 > 0 → 论文主张"无标签表示选择改进未知类划分"。
- 次判定：A2 − A-cat（同上）；描述：A2 选 cat 的比例、未知组数、NMI、v1 / v2 的 5 个指标。
- A2 若 g_cat 与 g_hand 在全部运行中都相等，A2 = v2，主判定为"未见差异"，如实报告。
- 不做多重比较校正；结果如实报告；之后齿轮箱 M 级也不再是未见数据。

## 5. 冻结时补充（写在任何确认运行之前）
- 数据：沙箱从 Hugging Face `Samlzy/MCC5-THU-Gearbox` 读取压缩包，sha256 `dcf7ba4b…` 与 Mendeley v2 相同；用未修改的 `extract_mcc5_m.py`（`478b2b60…`）提取，170 s。各输出文件大小与用户本地提取逐个相同。
  封存文件 `feat_m_sealed.npz` sha256 `b4d3294567a44f41a47e90c07dd8da3ae54aa49c772c0144deb77a33c06cae5e`；只看过 1000 / 2000 rpm 的窗口数与记录数（提取脚本结束时打印）。
- 划分（`default_rng([20261222, i])`，已算出）：
  G0 已知 gear_pitting_M｜未知 gear_wear_M、teeth_crack_M、teeth_break_and_bearing_outer_M；
  G1 gear_wear_M｜teeth_crack_M、teeth_break_M、teeth_break_and_bearing_inner_M；
  G2 teeth_crack_M｜gear_wear_M、teeth_break_and_bearing_inner_M、teeth_break_and_bearing_outer_M；
  G3 teeth_break_M｜gear_wear_M、teeth_break_and_bearing_inner_M、teeth_break_and_bearing_outer_M；
  G4 teeth_break_and_bearing_inner_M｜gear_pitting_M、gear_wear_M、teeth_crack_M；
  G5 teeth_break_and_bearing_outer_M｜gear_pitting_M、gear_wear_M、teeth_crack_M（已知类均另含 health）。
- 代码：`mcc5/data_m.py`（= motor/data_motor.py 换类别、种子、源域 3000 rpm；未解封时加载封存数据被 assert 拦住，已测）、`mcc5/run_a2gear.py`。去冗余（只用 3000 rpm）保留 242 / 261 个特征。
- A2 的组数 g = run_a.regroup 返回的未知组数（T_adapt 上合并后的组数）；g_cat < g_hand 用 cat，否则用 hand。hand 分组 = 在 v2 表示中按同一 regroup 重新分组（离心泵上 A-hand 与 v2 逐值相同）。同时报告 A-hand。
- 冒烟检查：源 = 目标 = 3000 rpm，5 步训练，2 个作业通过（数字无意义）。
