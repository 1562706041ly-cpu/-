# 预注册附录 D1（草稿）：跨工况数据 data-cs-v1

时间：2026-12-04T10:04Z（沙箱时钟，UTC）。状态：草稿，等待确认后推送。

**到本附录写成时，还没有任何模型在这些数据上训练过，也没有在这些数据上算过任何模型输出。** 生成数据时只看过信号的 RMS、1 倍转频相位（用于检查记录边界）和窗口 / 记录计数，没有看过任何按类别的特征或分类结果。

## 1. 用户已作的决定（有约束力）
1. 源域 = Motor 2 100 % 转速，目标域（开发用）= Motor 2 50 % 转速；75 % 转速封存，不读取。
2. 安装（两个域文件夹名相同）：healthy 1–3；bearing bpfo 1–3（motor BPFO）；bearing bpfi 1–2（motor BPFI，程度 3 因 50 % 文件损坏在两个域都不用）；bearing pump 1–3（pump bearing）；impeller 1–3；soft foot 1–2。共 16 个安装、6 类。
3. 类别组合（已知 0、1；未知 2、3、4）：
   - C1：已知 healthy、motor BPFO；未知 impeller、pump bearing、soft foot。
   - C2：已知 healthy、motor BPFI；未知 impeller、pump bearing、motor BPFO。
   - C3：已知 healthy、soft foot；未知 impeller、pump bearing、motor BPFI。
4. 列剔除规则（两个域相同，不看标签）：12 s 列在 ch1、ch2、ch4、ch5 任一通道上的去均值 RMS 与同一文件夹各列 RMS 中位数相差超过 20 %，就剔除。**这条规则是在看过 50 % 和 100 % 各列的 ch1 RMS 之后定的。**
5. 源域：已知类源域窗口的 10 % 有标签，按类和按安装平衡，确定性选择（固定种子）；其余源域窗口无标签。目标域：全部无标签，按记录分成 T_adapt（训练时无标签使用）和 T_eval（只用于评估），记录不跨边。

## 2. 设计选择
1. **记录** = 一次 60 s 测量 = column // 5；不满 5 列的最后一组自成一条记录。不用 data-da-v2 的 R1-merged：它依赖的相位跳变元数据只有 100 %、生成代码不在沙箱里，我另写的检测器在 100 % 上只与它在 3 / 16 个文件夹一致；50 % 名义边界的相位差统计量中位数 1.56 rad，符合独立测量的随机相位（π/2），列内边界中位数 0.23 rad。后果：名义记录内部可能有个别未发现的中断（不造成泄漏）；无法对单个边界排除"其实连续"的可能。
2. **T_adapt / T_eval**：每个目标安装的记录按编号排序，fold a 偶数名次 → T_adapt、奇数 → T_eval；fold b 反过来。3 个组合 × 2 折 = 6 个划分。要求每个目标安装剔除后 ≥ 2 条记录：**全部满足，6 个划分都可行**，最少的是 50 % impeller 1（2 条）。
3. **窗口**：长 2048，4 通道，原始幅值 float32；每个（域，安装）160 个；有效列之间按 floor 规则平均分配，列内居中等分，不重叠，没有随机数。
4. **标签**：已知类源域窗口的 10 %，两类相等；类内按安装平均分，不能整除时前面的安装多 1 个（C2、C3 的 healthy 为 14 / 13 / 13）。每个安装的有标签窗口 = 固定排列 `np.random.default_rng([20261204, 安装序号]).permutation(160)` 的前 k 个。**种子 20261204。**
5. **原始缓存**：所有有效列存为 (240000, 4) float32 npy（725 个，2.6 GB）；被剔除的 29 列另存（107 MB），只用于核对规则。磁盘空间足够，没有用"只存含窗口的列"的后备方案。
6. **交付**：所有 npz 都超过 95 MB，另写 float16 副本，切成 < 45 MB 的分卷，附带检查 sha256 的合并脚本。

## 3. 结果摘要
- 剔除：100 % 5 列（healthy 3: 6, 9；bearing bpfi 2: 9；bearing pump 1: 3；soft foot 1: 8）；50 % 24 列（healthy 3: 15, 18, 19, 29；bearing bpfo 1: 5, 7, 9；bearing bpfi 1: 13；bearing bpfi 2: 11；bearing pump 3: 5；impeller 1: 0, 1, 2, 4, 5, 6, 7；impeller 3: 0, 1；soft foot 1: 0, 1, 7, 9, 11）。
- 风险点：50 % impeller 1 只剩 3 列；其第 0 列只超出阈值 0.0008。fold a 中 50 % bearing bpfo 1 的 T_eval 只有 1 条记录、27 个窗口。
- 窗口：5120 个（每个域 2560）。各划分目标域 T_adapt / T_eval 窗口（记录）：C1 a 1371 (39) / 869 (28)，C1 b 869 (28) / 1371 (39)；C2 a 1351 (39) / 889 (29)，C2 b 889 (29) / 1351 (39)；C3 a 1215 (37) / 865 (27)，C3 b 865 (27) / 1215 (37)。
- 核对：`tools/verify_cs_v1.py` 51 项检查全部通过，包括窗口与原始缓存逐值相同、记录不跨边、无 75 % 路径、标签平衡、剔除规则、两次重新生成的 sha256 相同。

## 4. sha256
| 文件 | sha256 |
|---|---|
| pool_cs_v1.npz | `9aeccf5443890a3d6f44bd404785be25e968a8af773a6ad73e5bd3cbe0a8a4c1` |
| splits/cs_C1_folda.npz | `dbae16f4fd44d55cc09517580dd2c2aca37800dc2f1f288debe4c164d3f15246` |
| splits/cs_C1_foldb.npz | `cbef511aa16a9a051e07a6a7ed8b0e081eefa7c0e18fb0143f80d0b321aa3d3b` |
| splits/cs_C2_folda.npz | `2d5c14bba9ee43da95d8a2cfd54bbb58e8c1cf04a95d153136ca5df616bc8072` |
| splits/cs_C2_foldb.npz | `b73be8eb5d8ff1750cae1e1437ad093dd23c31473ce53e834fc18719a97c693f` |
| splits/cs_C3_folda.npz | `a035a9ce70552c7f10ec20d4978c04cd8bbad620942868a4bde787d65cd932ce` |
| splits/cs_C3_foldb.npz | `fc7d69854b0ef483af7a7e23f0b3cc57c52bf3e1b304e92429a4f8176467f6c0` |
| splits/split_assignment_cs_v1.tsv | `9d0e03589c9962999d1c4649e2deba4842f876442ead66af495f82e47ce6b0ae` |
| raw_cache/manifest_raw_cache_cs_v1.json | `9a00f20bb045da981aa4529f6fa9ac3ee4730a84578e044a5a42101b1c5f141d` |
| delivery/parts_sha256_cs_v1.json | `3c3ee9eb9aede89f260a91cc557f71467a954786a49a89f941c38ae9cd1bac97` |

其余文件（json、工具脚本、分卷）的 sha256 见 `README_data_cs_v1.md` 第 9.4 节和 `SHA256SUMS_cs_v1.txt`。

## 5. 与 75 % 封存的关系
没有解压、列出、打开或读取 75 % 转速的任何内容，没有接触封存文件夹。解压只按完整的 100 % / 50 % 文件名进行，核对脚本确认所有输出中没有 75 % 的路径或域值。

## 6. 对后续步骤的约束
- 训练只能使用：源域 `lab_src == True` 的标签、源域全部窗口（无标签部分不用标签）、目标域 `part_tgt == 0` 的窗口（不用标签）。`y_tgt` 和 `part_tgt == 1` 的窗口只在评估时使用。
- 本附录推送之后，剔除规则、记录定义、fold 规则、标签种子都不再修改；如需修改，另写附录并说明原因。
