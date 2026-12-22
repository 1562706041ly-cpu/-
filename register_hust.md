# 登记 hust-v1（冻结）：HUST 传动系统数据（ab 方向的确认数据，封存）

写定：2026-12-22，用户回复"开始吧，你感觉哪个更合适就采用那个"之后。草案经用户回复"同意"后冻结（2026-12-22），正文未改。特征提取代码 `extract_hust.py` 在冻结后、提取前写定（sha256 见 manifest）。
写定时：只读过数据集说明文档（Readme.pdf）、Google Drive 文件清单、一个文件的表头行与行数（262144 行 = 10.24 s）。
已下载 24 个 CSV 并计算 sha256（`raw_manifest.json`），**振动数值一个都没有解析过**。

## 0. 为什么选它（相对 HUST 轴承）
- 4 个单向振动通道（电机、左轴承座、右轴承座、齿轮箱），与离心泵的 4 通道时域窗口输入一致，CNN 不用改输入。
- 故障分布在不同部件（电机、轴承、轴、轴承座、皮带轮、齿轮），更像泵这类多部件传动链，未知故障的差异更大。
- 6 个稳定转速 20–70 Hz（3.5 倍跨度），跨转速难度足够。
- HUST 轴承（9 类、10 个转速）**保留不动**，作为以后的第二份确认数据（例如实验室数据推迟时）。

## 1. 数据
- 来源：[HUST Transmission System Dataset](https://github.com/CHAOZHAO-1/HUSTTransmissionsystem-dataset)（Zhao 等，ESWA 2025），Google Drive 文件夹 `1Jq8U8b_IjFwyiJ5ADEnG41UcrWdxmICh`。25.6 kHz，每个文件 1 次采集，10.24 s。
- 类别 8 个：Type1 正常；7 个单一故障：Type2 电机机械故障（motor_mech）、Type3 左轴承外圈（lbearing_outer）、Type4 轴裂纹（shaft_crack）、Type5 右轴承内圈（rbearing_inner）、Type6 轴承座翘曲（housing_warp）、Type7 皮带轮偏心（pulley_ecc）、Type8 齿轮缺齿（gear_missing）。复合故障 Type9–14 不用（保留）。
- 域：**源域 40 Hz；封存目标 20 Hz、70 Hz**。只下载了这 3 个转速；30、50、60 Hz 与时变工况不下载、不用（保留）。

## 2. 划分（6 个，已知 2 类 + 未知 3 类，K = 10）
未知类由 `np.random.default_rng([20261223, i])` 从其余 6 个故障中抽 3 个（已算出）：

| 划分 | 已知 | 未知 |
|---|---|---|
| T0 | 正常、motor_mech | rbearing_inner、housing_warp、gear_missing |
| T1 | 正常、lbearing_outer | shaft_crack、rbearing_inner、housing_warp |
| T2 | 正常、shaft_crack | motor_mech、housing_warp、pulley_ecc |
| T3 | 正常、rbearing_inner | shaft_crack、pulley_ecc、gear_missing |
| T4 | 正常、housing_warp | lbearing_outer、shaft_crack、pulley_ecc |
| T5 | 正常、pulley_ecc | lbearing_outer、shaft_crack、gear_missing |

## 3. 窗口、记录、标签
- 窗口：4 × 2048 点（80 ms），不重叠，每个文件 128 个。
- **每类每转速只有 1 次采集**，所以把每个文件按时间切成 8 段（每段 16 个窗口，1.28 s）作为"记录"；目标域偶数段 → T_adapt，奇数段 → T_eval。隔离比按独立采集划分弱（与离心泵 impeller 2 的例外相同），论文写明。
- 源域：已知类窗口 10 %（每类 12 个）有标签，8 段平均分配（每段 1–2 个），用 `default_rng([20261223, 100 + 类序号])` 的固定排列选；未知类源域窗口无标签。

## 4. 特征（新数据没有键相，用频率域，不做阶次跟踪）
- 每通道 43 个：时域 7 个（RMS、峰峰值、峭度、偏度、峰值因子、脉冲因子、波形因子）；功率谱（Hann）20 Hz–10 kHz 对数等分 24 带能量；包络谱（1–10 kHz 带通 4 阶 Butterworth、零相位、Hilbert 包络、去均值、Hann）5 Hz–1 kHz 对数等分 12 带能量。没有频点的带取最近频点。4 通道共 172 个。
- 恒正的特征取对数（偏度不取）；Spearman |ρ| > 0.95 去冗余只用源域 40 Hz。之后的标准化、去偏移等与冻结方法相同。
- CNN 输入：逐窗口、逐通道 z-score 的原始窗口（与离心泵相同）。

## 5. 封存与顺序
1. 用户同意本草案 → 冻结并推送（含 24 个文件的 sha256）。
2. 提取特征：40 Hz 写入公开文件；20、70 Hz 写入 `feat_hust_sealed.npz`，只记录 sha256 与窗口数，不打开。
3. ab 开发结束、选定方法冻结后，另立 ab-confirm 登记（方法、判定），用户同意后解封，只运行一次。
4. 解封后 HUST 传动系统不再是未见数据。

## 6. 冻结时补充（提取时发现，写在任何特征被查看之前）
- 每个 CSV 实际有 262143 行数据（表头之外；说明文档写 262144），所以每个文件取 **127 个**完整窗口（不是 128 个）；8 段中前 7 段各 16 个窗口，最后一段 15 个。有标签窗口仍为每个已知类 12 个。
