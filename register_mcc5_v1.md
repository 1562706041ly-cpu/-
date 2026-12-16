# 登记 mcc5-v1：MCC5-THU 齿轮箱跨转速开集检验（数据与特征部分，冻结）

写定：2026-12-16，用户回复"同意"草稿 `register_mcc5_v1_draft.md` 后。写定时振动信号一列都没有读过（只有 `inspect_mcc5.json` 中的转速、扭矩统计）。

## 1. 数据
- MCC5-THU 第 2 版 zip，sha256 `dcf7ba4b2d375c951ea57baf9bf90db4b3196982b324a13d85b187f286116b86`。
- 类别 8 个：health、miss_teeth、gear_pitting_H、gear_wear_H、teeth_crack_H、teeth_break_H、teeth_break_and_bearing_inner_H、teeth_break_and_bearing_outer_H（共 96 个 CSV）。L、M 程度不用。
- 域：源域 3000 rpm，开发目标 2000 rpm，**封存目标 1000 rpm**。
- 稳定段、高负载档、窗口、特征：完全按 `extract_mcc5.py`（sha256 `b1cad4c6…`）执行，规则见该文件开头的说明。相对草稿的一处改动：阶次谱上限由 120 改为 100，因为每转 256 点的角度采样，抗混叠后可用阶次最高约 102。
- 每个稳定段 = 一条记录。窗口 16 转，步长 8 转（50 % 重叠），窗口不跨记录。

## 2. 划分（6 个，与离心泵相同：已知 2 类 + 未知 3 类，K = 10）
未知类由 `np.random.default_rng([20261216, i])` 从其余 6 个故障中无放回抽 3 个（已在写定时算出）：

| 划分 | 已知 | 未知 |
|---|---|---|
| M0 | health、miss_teeth | gear_wear_H、teeth_crack_H、teeth_break_and_bearing_inner_H |
| M1 | health、gear_pitting_H | miss_teeth、teeth_crack_H、teeth_break_and_bearing_outer_H |
| M2 | health、gear_wear_H | miss_teeth、teeth_crack_H、teeth_break_and_bearing_outer_H |
| M3 | health、teeth_crack_H | gear_wear_H、teeth_break_H、teeth_break_and_bearing_inner_H |
| M4 | health、teeth_break_H | teeth_crack_H、teeth_break_and_bearing_inner_H、teeth_break_and_bearing_outer_H |
| M5 | health、teeth_break_and_bearing_inner_H | gear_pitting_H、gear_wear_H、teeth_crack_H |

- 源域：该划分 5 类在 3000 rpm 的全部窗口；已知类窗口的 10 % 有标签，两类相等，在每类内按记录尽量平均分，选择用 `np.random.default_rng([20261216, 100 + 类序号])` 的固定排列；未知类源域窗口无标签。
- 目标域：该划分 5 类在目标转速的全部窗口；记录按 (文件名, 段号) 排序后，在每类内交替分为 T_adapt（偶数位）/ T_eval（奇数位）。
- 一个划分只有一个 fold（不像离心泵分 a / b）。

## 3. 特征预处理（沙箱）
- 只用源域窗口做 Spearman 去冗余：按特征名顺序，与已保留特征 |ρ| > 0.95 的去掉。
- 恒为正的特征（RMS、峰峰值、峭度、峰值因子、脉冲因子、波形因子、所有能量、比值）取对数；偏度不取。
- 之后的按域标准化、去偏移、L2，以及方法 v1 / v2 / v3，全部用冻结代码，不改。

## 4. 封存规则
- `feat_mcc5_sealed1000.npz` 和 `win_mcc5_1000.npz` 留在用户电脑上，不上传；只上传 `manifest_mcc5_features.json`，其中记录它们的 sha256。
- 解封条件：优化版 v3 在 2000 rpm 上设计完毕并冻结（另立登记），且用户同意。
- 解封后只跑一次，结果如实报告。

## 5. 之后的登记（另立）
- mcc5-dev：2000 rpm 上原样运行 v1 / v2 / v3（种子 0–9）与机制分析；优化版 v3 的候选臂和选择规则在运行候选臂之前登记。
- mcc5-confirm：1000 rpm 一次性确认；基线在用户 GPU 上运行（种子 0–2）。
