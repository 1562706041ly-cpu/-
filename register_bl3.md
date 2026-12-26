# 登记 bl3：OVANet、DCC 在三份新设备上补跑（冻结后运行）

写定：2026-12-26，基线实现审查（baseline-audit-v1）之后、任何 bl3 运行之前。

- 方法：OVANet、DCC，**配置与 cmp-mt 完全相同，不调参**。代码相对 cmp-mt 只改两处（diff 见 `diff_vs_cmp_mt.txt`）：`cs_adapter.py` 接受新的域对与 3 / 4 / 6 通道；`baselines_cmp2.py` 中 SpecEnc 的输入通道数改为由数据决定（原固定为 4；OVANet 原本就由数据决定）。
- 数据：齿轮箱 M 级 3000→1000 / 2000（G0–G5）、电机 2000→1000 / 3000（R0–R5）、HUST 传动 40→20 / 70 Hz（T0–T5）。划分文件由 `make_splits_bl3.py` 从方法使用的数据包（ab_gearm / ab_motor / ab_hust，sha256 见 data_sha256_r1.json）生成：源域行、有标签掩码、T_adapt / T_eval 行与标签与 v1 / v2 **逐行相同**；内容 sha256 写在 `content_sha256_bl3.json`，用户端生成时核对。窗口为数据包中的原始 float16 窗口（电机、齿轮箱为降采样到 2048 点的角度域窗口，HUST 为时域窗口）。
- 运行：2 个方法 × 36 个单元 × 种子 0–2 = 216 个，用户 GPU。
- 评估：沙箱统一评估器（`evaluate_cmp.evaluate_final`），并核对 T_eval 顺序。
- 判定（单元 = (目标, 划分)，种子 0–2 平均，每份数据 12 个单元；自助 95 %，10000 次，default_rng(0)）：v1、v2 − OVANet、DCC 的 H 与未知聚类准确率（v1、v2 用已有的种子 0–2 结果）。判为未知的 T_adapt 窗口 < 3 时未知聚类记 NaN（与以往相同）。
- 冒烟：沙箱 CPU 20 步，3 份数据各 1 个单元 × 2 个方法通过（数字无意义）。
