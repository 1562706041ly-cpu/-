# 跨工况数据包 data-cs-v1：源域 Motor 2 100 %，目标域 Motor 2 50 %

生成时间：2026-12-04T10:04Z（沙箱时钟，UTC）。只用 CPU；Python 3.11.15，numpy 2.4.6。到目前为止**没有任何模型在这些数据上训练过**。

## 1. 结论
- 源域 = Motor 2 100 % 转速，目标域（开发用）= Motor 2 50 % 转速。75 % 转速保持封存，没有读取（见第 10 节）。
- 16 个安装（两个域里文件夹名相同），6 类；每个安装每个域 160 个窗口，共 5120 个窗口（4 通道 × 2048 点，float32，原始幅值，单位 g）。
- 列剔除规则按用户决定执行：100 % 剔除 5 列，50 % 剔除 24 列（列表见第 4 节）。
- 6 个划分（C1、C2、C3 × fold a、fold b）**全部可行**：剔除后每个目标安装至少有 2 条记录。没有需要特殊处理的不可行情况。
- 最需要注意的一个安装：50 % 的 `impeller 1` 有 10 列，剔除了 7 列，只剩 3 列、2 条记录（r0 一列 53 个窗口，r1 两列 107 个窗口）。它的第 0 列只超出阈值 0.0008（通道 5 偏差 -0.2008），是所有列里离阈值最近的一列。规则是事先定死的，所以照样剔除。
- 核对脚本 51 项检查全部通过（第 9 节），其中包括两次重新生成结果的 sha256 逐字节相同。

## 2. 原始数据
- 内层压缩包：`/projects/sandbox/raw-bruinsma/outer/Dataset/Dataset.7z`，解压工具 `/projects/sandbox/.work/7zz/7zz`。
- 每次只按完整文件名解压 4 个文件（不用通配符，加 `-r-`），例如 `Vibration/Motor-2/50/soft foot 1/Vibration_Motor-2_50_time-soft foot 1-ch1.csv`。脚本只能从 `('100', '50')` 拼出路径，每条路径都经过 `assert_allowed_path` 检查；解压后再核对落盘的文件集合是否正好是请求的 4 个文件。
- CSV 格式：表头 `time,0,1,…`，第一列是时间（核对过：等于 (i+1)/20000 s，最大偏差 3.6e-15 s），之后每列是一个 12 s 的测量块（240000 点，20 kHz，单位 g）。5 个相邻的列是一次 60 s 的测量。
- 使用通道 ch1、ch2、ch4、ch5（电机非驱动端水平、电机驱动端垂直、泵驱动端水平、泵非驱动端垂直），不用 ch3。
- 每个文件夹的 CSV 解析完立刻删除。解析时把数值转成 float32（CSV 里的值和 float32 的差最大 1.4e-6 g）。
- 测量总表 `measurement overview.xlsx` 显示同一次安装依次在 100 %、75 %、50 % 下测量（引自之前的核对文档第 6 节），所以两个域里同名的文件夹是同一次安装，域偏移只来自工况（转速及相应的压力、流量）变化。

## 3. 安装与类别（用户决定 1、2）
| 类别 | 安装（两个域相同） |
|---|---|
| healthy | healthy 1, healthy 2, healthy 3 |
| motor BPFO（电机轴承外圈） | bearing bpfo 1, 2, 3 |
| motor BPFI（电机轴承内圈） | bearing bpfi 1, 2（程度 3 在 50 % 下文件损坏，两个域都不用） |
| pump bearing（泵轴承） | bearing pump 1, 2, 3 |
| impeller（叶轮） | impeller 1, 2, 3 |
| soft foot | soft foot 1, 2 |

| 组合 | 已知类（标签 0、1） | 未知类（标签 2、3、4） |
|---|---|---|
| C1 | healthy, motor BPFO | impeller, pump bearing, soft foot |
| C2 | healthy, motor BPFI | impeller, pump bearing, motor BPFO |
| C3 | healthy, soft foot | impeller, pump bearing, motor BPFI |

每个组合只用这 5 类的安装；第 6 类在该组合的两个域里都不出现。

## 4. 列剔除规则（用户决定 3）
**规则：** 对每个 12 s 列、每个使用的通道（ch1、ch2、ch4、ch5），先去均值再算 RMS；如果在任何一个通道上，该列 RMS 与同一文件夹（同一安装、同一域）所有列 RMS 中位数的相对偏差超过 20 %，就剔除这一列。两个域用同一规则，不看标签。RMS 在 float64 下由 float32 缓存计算。

**规则的来历：** 这条规则是在看过 50 % 和 100 % 各列的 ch1 RMS（`/projects/sandbox/.work/pub50/counts_ch1_rms.json`）之后定下的，不是在看数据之前定的。ch2、ch4、ch5 的 RMS 是在规则定下之后才算出来的。按 4 个通道执行后剔除的列比只看 ch1 时多：
- 50 %：24 列中只有 5 列是 ch1 超限（bearing pump 3 第 5 列，impeller 3 第 0、1 列，soft foot 1 第 0、1 列，和之前 ch1 核对提示的一致）；其余 19 列只在泵侧通道 ch4 / ch5 超限，其中 12 列偏高很多（偏差 +1.2 到 +5.2，即 RMS 为中位数的 2.2–6.2 倍），可能是泵侧的冲击或瞬态，我没有逐一看波形；另外 7 列是 impeller 1 通道 5 的缓慢漂移（见下）以及 bearing bpfi 1 第 13 列（+0.33）、healthy 3 第 18 列（+0.48）。这 19 列的 ch1、ch2 偏差都在 ±5 % 以内。
- 100 %：5 列都不是 ch1 超限：healthy 3 第 9 列和 soft foot 1 第 8 列是 ch2 偏低约 21 %；healthy 3 第 6 列、bearing bpfi 2 第 9 列、bearing pump 1 第 3 列是 ch4 / ch5 偏高 33–83 %。

**剔除的列（列号从 0 开始）：**

| 域 | 安装 | 剔除的列 |
|---|---|---|
| 100 % | healthy 3 | 6, 9 |
| 100 % | bearing bpfi 2 | 9 |
| 100 % | bearing pump 1 | 3 |
| 100 % | soft foot 1 | 8 |
| 50 % | healthy 3 | 15, 18, 19, 29 |
| 50 % | bearing bpfo 1 | 5, 7, 9 |
| 50 % | bearing bpfi 1 | 13 |
| 50 % | bearing bpfi 2 | 11 |
| 50 % | bearing pump 3 | 5 |
| 50 % | impeller 1 | 0, 1, 2, 4, 5, 6, 7 |
| 50 % | impeller 3 | 0, 1 |
| 50 % | soft foot 1 | 0, 1, 7, 9, 11 |

100 % 共 5 列，50 % 共 24 列。每列每个通道的 RMS 和相对偏差都写在 `raw_cache/manifest_raw_cache_cs_v1.json`。

- 50 % `impeller 1`：通道 5 的 RMS 在 10 列里从 0.036 g 慢慢升到 0.056 g，中位数 0.047 g 落在中间，两头的列偏差都在 20 % 左右（-0.2008 到 +0.265）；第 5、7 列还有冲击。结果只剩第 3、8、9 列。
- 50 % `soft foot 1`：第 0、1 列四个通道都偏高（开始测量时的过渡过程，与之前 ch1 核对的结果一致），第 7、9、11 列是泵侧冲击。

## 5. 记录定义
**定义：** 一条记录 = 一次 60 s 测量 = 同一文件夹中 `column // 5` 相同的列；最后一组不满 5 列时自成一条记录（如 100 % healthy 1 的第 65–67 列是 r13，50 % bearing bpfo 3 的第 15–16 列是 r3）。记录键 `域|安装|r编号`；编号是剔除之前的原始编号，所以剔除后编号可以不连续（本数据包里没有出现整条记录被剔除的情况）。

**为什么不用 R1-merged：** 100 % 数据包 data-da-v2 用 R1-merged 规则，把名义测量（column // 5）和"相位跳变测量"合并。在 50 % 上这条规则用不了，也没有必要：
1. 用不了：R1-merged 的输入是 `phase_jump_meta/Motor-2_100/*.json`，生成它们的代码不在沙箱里，50 % 也没有对应文件。我另写了一个检测器（`tools/phase_check_cs_v1.py`：每个边界前后各 1 s，按 1 倍转频拟合相位，看 4 个通道相位差的中位数，阈值 1 rad），它在 100 % 上和 data-da-v2 的元数据只在 3 / 16 个文件夹上完全一致。可见"相位跳变边界"依赖具体实现，不能当作可以移植到 50 % 的客观事实。
2. 没有必要：按统计量整体看，名义边界（每 5 列）和列内边界差别很明显，与"每 5 列是一次独立测量"一致：

| 域 | 名义边界数 | 统计量中位数 | ≥ 1 rad | < 0.5 rad | 非名义边界数 | 统计量中位数 | ≥ 1 rad |
|---|---|---|---|---|---|---|---|
| 100 % | 63 | 1.44 | 39 | 8 | 314 | 0.20 | 8 |
| 50 % | 58 | 1.56 | 35 | 11 | 287 | 0.23 | 12 |

如果新测量的起始相位是随机的，统计量的中位数应为 π/2 ≈ 1.57，低于 1 rad 的比例约 32 %，低于 0.5 rad 的约 16 %。50 % 的名义边界正好符合（1.56；23 / 58 = 40 % 低于 1 rad；11 / 58 = 19 % 低于 0.5 rad）。所以单个名义边界"没检测到跳变"并不说明那里是连续的，而是随机相位碰巧接近。50 % 的 12 个非名义检测里有 5 个紧挨着被剔除的冲击列（bearing bpfo 1 边界 8；impeller 3 边界 1；soft foot 1 边界 0、1、6），其余 7 个（healthy 1 边界 0；bearing bpfo 2 边界 2；bearing bpfo 3 边界 6、11；impeller 3 边界 5、12、15）没有其他证据，impeller 3 在 100 % 上也有同样多的非名义检测，说明它的 1 倍转频相位本身不稳。逐边界结果在 `phase_check_cs_v1.json`。

**后果：** 两个域都用 column // 5。(a) 如果某条名义记录内部其实有一次中断，那条记录只是不那么均匀，不会造成泄漏，因为整条记录只在 T_adapt 或 T_eval 的一边。(b) 如果某个名义边界其实是连续的，相邻两条记录在时间上相连，而 fold 规则正好把相邻记录分到两边，这时两边会有时间上相邻的数据。统计量分布没有显示这种情况，但对单个边界无法排除。(c) 这一定义和 100 % 的 data-da-v2（R1-merged）不同；本数据包里 100 % 的记录只作元数据，源域不按记录划分。

## 6. 窗口
- 每个（域，安装）160 个窗口，长 2048，4 通道（1、2、4、5），float32 原始幅值，不做任何标准化。依赖幅值的特征需要在每个域内各自标准化（50 % 的 RMS 约为 100 % 的 0.5–0.6 倍）。
- 位置规则（没有随机数）：有效列按列号排序，共 K 列；第 j 列分到 n_j = floor((j+1)·160/K) − floor(j·160/K) 个窗口；在有 n 个窗口的列内，段长 S = 240000 / n，第 i 个窗口的起点 = floor(i·S + (S − 2048)/2)（居中放在自己的段里，互不重叠，因为 n ≤ 117）。
- 每个窗口保存：domain、installation、class_name、severity、column、record（= column // 5）、record_key、start。
- 这与 100 % 的旧窗口池 `pool_motor2_100_ch1245.npz`（160 个窗口随机取在 2048 网格上）不同，两者的窗口不能一一对应。

**每个安装、每个域的列、记录和窗口数（每个记录后面是窗口数）：**

| 安装 | 类别 | 100 % 列数（有效/总） | 100 % 记录数 | 100 % 每记录窗口 | 50 % 列数（有效/总） | 50 % 记录数 | 50 % 每记录窗口 |
|---|---|---|---|---|---|---|---|
| healthy 1 | healthy | 68/68 | 14 | r0:11 / r1:12 / r2:12 / r3:12 / r4:11 / r5:12 / r6:12 / r7:12 / r8:11 / r9:12 / r10:12 / r11:12 / r12:11 / r13:8 | 55/55 | 11 | r0:14 / r1:15 / r2:14 / r3:15 / r4:14 / r5:15 / r6:14 / r7:15 / r8:14 / r9:15 / r10:15 |
| healthy 2 | healthy | 60/60 | 12 | r0:13 / r1:13 / r2:14 / r3:13 / r4:13 / r5:14 / r6:13 / r7:13 / r8:14 / r9:13 / r10:13 / r11:14 | 55/55 | 11 | r0:14 / r1:15 / r2:14 / r3:15 / r4:14 / r5:15 / r6:14 / r7:15 / r8:14 / r9:15 / r10:15 |
| healthy 3 | healthy | 58/60 | 12 | r0:13 / r1:9 / r2:13 / r3:14 / r4:14 / r5:14 / r6:14 / r7:13 / r8:14 / r9:14 / r10:14 / r11:14 | 51/55 | 11 | r0:15 / r1:16 / r2:16 / r3:6 / r4:16 / r5:12 / r6:16 / r7:15 / r8:16 / r9:16 / r10:16 |
| bearing bpfo 1 | motor BPFO | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 12/15 | 3 | r0:66 / r1:27 / r2:67 |
| bearing bpfo 2 | motor BPFO | 20/20 | 4 | r0:40 / r1:40 / r2:40 / r3:40 | 15/15 | 3 | r0:53 / r1:53 / r2:54 |
| bearing bpfo 3 | motor BPFO | 20/20 | 4 | r0:40 / r1:40 / r2:40 / r3:40 | 17/17 | 4 | r0:47 / r1:47 / r2:47 / r3:19 |
| bearing bpfi 1 | motor BPFI | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 19/20 | 4 | r0:42 / r1:42 / r2:33 / r3:43 |
| bearing bpfi 2 | motor BPFI | 14/15 | 3 | r0:57 / r1:45 / r2:58 | 14/15 | 3 | r0:57 / r1:57 / r2:46 |
| bearing pump 1 | pump bearing | 14/15 | 3 | r0:45 / r1:57 / r2:58 | 15/15 | 3 | r0:53 / r1:53 / r2:54 |
| bearing pump 2 | pump bearing | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 15/15 | 3 | r0:53 / r1:53 / r2:54 |
| bearing pump 3 | pump bearing | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 14/15 | 3 | r0:57 / r1:45 / r2:58 |
| impeller 1 | impeller | 25/25 | 5 | r0:32 / r1:32 / r2:32 / r3:32 / r4:32 | 3/10 | 2 | r0:53 / r1:107 |
| impeller 2 | impeller | 5/5 | 1 | r0:160 | 15/15 | 3 | r0:53 / r1:53 / r2:54 |
| impeller 3 | impeller | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 15/17 | 4 | r0:32 / r1:53 / r2:53 / r3:22 |
| soft foot 1 | soft foot | 14/15 | 3 | r0:57 / r1:45 / r2:58 | 7/12 | 3 | r0:68 / r1:69 / r2:23 |
| soft foot 2 | soft foot | 15/15 | 3 | r0:53 / r1:53 / r2:54 | 15/15 | 3 | r0:53 / r1:53 / r2:54 |

每类窗口数（每个域相同）：healthy 480，motor BPFO 480，motor BPFI 320，pump bearing 480，impeller 480，soft foot 320。100 % 的 `impeller 2` 只有 1 条记录，但它在源域，源域不按记录划分，不受影响。

## 7. 源域标签选择（用户决定 4）
- 只给已知类（healthy 和该组合的已知故障类）的源域窗口打标签，数量 = 已知类源域窗口数的 10 %，两类各一半；类内按安装尽量平均分（不能整除时，按固定顺序前面的安装多 1 个）。其他源域窗口（已知类剩下的 90 %，以及全部未知类）都无标签。
  - C1：已知类 960 个窗口 → 96 个有标签，healthy 48（每个安装 16），motor BPFO 48（每个安装 16）。
  - C2：已知类 800 个窗口 → 80 个，healthy 40（healthy 1/2/3 = 14/13/13），motor BPFI 40（每个安装 20）。
  - C3：已知类 800 个窗口 → 80 个，healthy 40（14/13/13），soft foot 40（每个安装 20）。
- C2、C3 里"每类相等"和"每个安装相等"不能同时严格成立（40 不能被 3 整除）。我优先保证总数正好 10 %、两类相等，healthy 的安装之间差 1 个。
- 选哪些窗口：每个源域安装按池中顺序排好它的 160 个窗口，取固定排列 `np.random.default_rng([20261204, 安装序号]).permutation(160)` 的前 k 个。**种子固定为 20261204**，这是整个数据包里唯一用到随机数的地方。这个排列和组合无关，所以有标签集合是嵌套的：C2、C3 的 healthy 有标签窗口相同，并且是 C1 的子集。fold a 和 fold b 的源域和标签完全相同。
- 目标域全部无标签。

## 8. T_adapt / T_eval 划分
- 每个目标安装（50 %）的记录（剔除后）按编号排序；fold a：排名为偶数的记录进 T_adapt（part_tgt = 0），奇数的进 T_eval（part_tgt = 1）；fold b：反过来。没有随机数。一条记录的窗口只在一边。
- 可行性：每个目标安装至少 2 条记录。剔除后最少的是 `impeller 1`（2 条），**6 个划分全部可行，没有不可行的情况**。所有类、所有目标安装在每个划分的两边都有窗口。
- 每边窗口最少的情况：fold a 中 50 % `bearing bpfo 1` 的 T_eval 只有 r1 一条记录、27 个窗口（这条记录 5 列里剔除了 3 列）。

**fold a 中每个目标安装的归属（fold b 正好相反）：**

| 目标安装（50 %） | 记录（剔除后） | fold a 的 T_adapt 记录（窗口） | fold a 的 T_eval 记录（窗口） |
|---|---|---|---|
| healthy 1 | r0–r10 | r0, r2, r4, r6, r8, r10（85） | r1, r3, r5, r7, r9（75） |
| healthy 2 | r0–r10 | r0, r2, r4, r6, r8, r10（85） | r1, r3, r5, r7, r9（75） |
| healthy 3 | r0–r10 | r0, r2, r4, r6, r8, r10（95） | r1, r3, r5, r7, r9（65） |
| bearing bpfo 1 | r0, r1, r2 | r0, r2（133） | r1（27） |
| bearing bpfo 2 | r0, r1, r2 | r0, r2（107） | r1（53） |
| bearing bpfo 3 | r0, r1, r2, r3 | r0, r2（94） | r1, r3（66） |
| bearing bpfi 1 | r0, r1, r2, r3 | r0, r2（75） | r1, r3（85） |
| bearing bpfi 2 | r0, r1, r2 | r0, r2（103） | r1（57） |
| bearing pump 1 | r0, r1, r2 | r0, r2（107） | r1（53） |
| bearing pump 2 | r0, r1, r2 | r0, r2（107） | r1（53） |
| bearing pump 3 | r0, r1, r2 | r0, r2（115） | r1（45） |
| impeller 1 | r0, r1 | r0（53） | r1（107） |
| impeller 2 | r0, r1, r2 | r0, r2（107） | r1（53） |
| impeller 3 | r0, r1, r2, r3 | r0, r2（85） | r1, r3（75） |
| soft foot 1 | r0, r1, r2 | r0, r2（91） | r1（69） |
| soft foot 2 | r0, r1, r2 | r0, r2（107） | r1（53） |

**各划分每类的窗口数和记录数：**

**C1_folda**（源域 2240 窗口，其中有标签 96；目标域 2240 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 48 | 265 / 18 | 215 / 15 |
| 1 | motor BPFO | 480 | 48 | 334 / 6 | 146 / 4 |
| 2 | impeller | 480 | 0 | 245 / 5 | 235 / 4 |
| 3 | pump bearing | 480 | 0 | 329 / 6 | 151 / 3 |
| 4 | soft foot | 320 | 0 | 198 / 4 | 122 / 2 |
| | 合计 | 2240 | 96 | 1371 / 39 | 869 / 28 |

**C1_foldb**（源域 2240 窗口，其中有标签 96；目标域 2240 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 48 | 215 / 15 | 265 / 18 |
| 1 | motor BPFO | 480 | 48 | 146 / 4 | 334 / 6 |
| 2 | impeller | 480 | 0 | 235 / 4 | 245 / 5 |
| 3 | pump bearing | 480 | 0 | 151 / 3 | 329 / 6 |
| 4 | soft foot | 320 | 0 | 122 / 2 | 198 / 4 |
| | 合计 | 2240 | 96 | 869 / 28 | 1371 / 39 |

**C2_folda**（源域 2240 窗口，其中有标签 80；目标域 2240 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 40 | 265 / 18 | 215 / 15 |
| 1 | motor BPFI | 320 | 40 | 178 / 4 | 142 / 3 |
| 2 | impeller | 480 | 0 | 245 / 5 | 235 / 4 |
| 3 | pump bearing | 480 | 0 | 329 / 6 | 151 / 3 |
| 4 | motor BPFO | 480 | 0 | 334 / 6 | 146 / 4 |
| | 合计 | 2240 | 80 | 1351 / 39 | 889 / 29 |

**C2_foldb**（源域 2240 窗口，其中有标签 80；目标域 2240 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 40 | 215 / 15 | 265 / 18 |
| 1 | motor BPFI | 320 | 40 | 142 / 3 | 178 / 4 |
| 2 | impeller | 480 | 0 | 235 / 4 | 245 / 5 |
| 3 | pump bearing | 480 | 0 | 151 / 3 | 329 / 6 |
| 4 | motor BPFO | 480 | 0 | 146 / 4 | 334 / 6 |
| | 合计 | 2240 | 80 | 889 / 29 | 1351 / 39 |

**C3_folda**（源域 2080 窗口，其中有标签 80；目标域 2080 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 40 | 265 / 18 | 215 / 15 |
| 1 | soft foot | 320 | 40 | 198 / 4 | 122 / 2 |
| 2 | impeller | 480 | 0 | 245 / 5 | 235 / 4 |
| 3 | pump bearing | 480 | 0 | 329 / 6 | 151 / 3 |
| 4 | motor BPFI | 320 | 0 | 178 / 4 | 142 / 3 |
| | 合计 | 2080 | 80 | 1215 / 37 | 865 / 27 |

**C3_foldb**（源域 2080 窗口，其中有标签 80；目标域 2080 窗口）

| 标签 | 类别 | 源域窗口 | 源域有标签 | T_adapt 窗口 / 记录 | T_eval 窗口 / 记录 |
|---|---|---|---|---|---|
| 0 | healthy | 480 | 40 | 215 / 15 | 265 / 18 |
| 1 | soft foot | 320 | 40 | 122 / 2 | 198 / 4 |
| 2 | impeller | 480 | 0 | 235 / 4 | 245 / 5 |
| 3 | pump bearing | 480 | 0 | 151 / 3 | 329 / 6 |
| 4 | motor BPFI | 320 | 0 | 142 / 3 | 178 / 4 |
| | 合计 | 2080 | 80 | 865 / 27 | 1215 / 37 |

fold a 的 T_adapt 比 T_eval 大（3 条记录的安装是 2 : 1），fold b 正好相反。两折合起来，每条目标记录正好在 T_eval 里出现一次。

## 9. 文件和核对
### 9.1 文件内容
| 路径 | 说明 |
|---|---|
| `pool_cs_v1.npz` | 窗口池：`X` (5120, 4, 2048) float32；`domain`（'100' / '50'）、`installation`、`class_name`、`severity`、`column`、`record`、`record_key`、`start`；`channels` [1, 2, 4, 5]、`sample_rate_hz` 20000、`window_size` 2048。顺序：域（100、50）× 安装 × 列 × 起点 |
| `pool_cs_v1.json` | 池清单：sha256、每个（域，安装）的剔除列、有效列、记录、每记录 / 每列窗口数 |
| `splits/cs_{C1,C2,C3}_fold{a,b}.npz` | 划分：`X_src`、`y_src`（本组合的类别号，**只有 `lab_src` 为 True 的窗口可以在训练中用标签**）、`lab_src`、`meta_src`、`X_tgt`、`y_tgt`（只用于评估）、`part_tgt`（0 = T_adapt，1 = T_eval）、`meta_tgt`；`class_names`、`known_labels` [0, 1]、`unknown_labels` [2, 3, 4]、`label_map`（如 `2:impeller:unknown`）、`source_domain`、`target_domain`、`combo`、`fold`、`split_feasible`、`pool_sha256`、`label_seed`。`meta_*` 是结构化数组，字段 `pool_index, installation, class_name, severity, record, column, start` |
| `splits/split_assignment_cs_v1.tsv` | 每个划分的每个目标窗口一行：划分、池索引、记录、侧 |
| `splits/splits_cs_v1.json` | 每个划分、每类的窗口数和记录数，每个文件的 sha256 |
| `raw_cache/100/<安装>/col_XXX.npy`、`raw_cache/50/<安装>/col_XXX.npy` | 有效列的原始数据，(240000, 4) float32，通道 1、2、4、5，共 725 个文件，2.6 GB |
| `raw_cache_excluded/<域>/<安装>/col_XXX.npy` | 被剔除的 29 列，同样格式，107 MB。只用于核对剔除规则，不能用于取窗口或算特征 |
| `raw_cache/manifest_raw_cache_cs_v1.json` | 754 个缓存文件的 sha256、每列每通道 RMS、相对偏差、是否有效，以及原始压缩包内的路径 |
| `phase_check_cs_v1.json` | 第 5 节相位连续性检查的逐边界结果 |
| `delivery/parts/*_f16.npz.partNN`、`delivery/parts_sha256_cs_v1.json`、`delivery/merge_cs_v1.py` | 供 GitHub 交付的 float16 副本（见 9.2） |
| `tools/common_cs_v1.py` | 常量（安装、组合、阈值、种子）和 75 % 路径保护 |
| `tools/build_raw_cache_cs_v1.py` | 解压 → 解析 → 缓存 → 剔除规则 → 删除 CSV |
| `tools/phase_check_cs_v1.py` | 相位连续性检查（第 5 节） |
| `tools/make_pool_cs_v1.py`、`tools/make_splits_cs_v1.py`、`tools/make_delivery_cs_v1.py` | 窗口池、划分、交付副本 |
| `tools/verify_cs_v1.py` | 核对脚本 |
| `logs/*.txt` | 生成和核对日志 |

重新生成（环境变量 `PYTHONPATH=/projects/sandbox/data-v2-work/npl`）：

```
python tools/build_raw_cache_cs_v1.py      # 约 2.5 分钟，只在需要重建缓存时运行
python tools/phase_check_cs_v1.py
python tools/make_pool_cs_v1.py
python tools/make_splits_cs_v1.py
python tools/make_delivery_cs_v1.py
python tools/verify_cs_v1.py
```

### 9.2 交付副本（float16）
所有窗口池和划分文件都超过 95 MB（137–169 MB），所以另写了 float16 副本：键和原文件相同，只有 `X`、`X_src`、`X_tgt` 转成 float16；每个副本切成 41,943,040 字节（< 45 MB）的分卷。float16 与原 float32 的最大绝对差 0.0075 g（数据最大幅值 22.0 g）。合并：`python delivery/merge_cs_v1.py --dest <目录>`，脚本检查每个分卷和合并后文件的 sha256，最后一行打印 `RESULT: ALL OK`。读取时用 `X.astype(np.float32)`。

### 9.3 核对结果（`tools/verify_cs_v1.py`，日志 `logs/verify_cs_v1_log.txt`）
51 项检查全部通过：
- A 原始缓存：754 个文件的 sha256、形状、dtype 都与清单一致；没有清单之外的文件；缓存里只有 100 和 50 两个域。另外重新解压了 3 个文件夹（100 % impeller 2、50 % impeller 1、50 % soft foot 1），清单逐字节相同。
- B 剔除规则：从缓存重新计算 RMS 并套用规则，结果与清单完全一致；离阈值最近的列差 0.0008（50 % impeller 1 第 0 列）。
- C 窗口池：每个（域，安装）160 个窗口，位置与规则一致，不重叠，不来自剔除列；5120 个窗口与缓存切片逐值相同。
- D 划分：X_src / X_tgt 与池一致（因此与原始缓存一致）；源域全是 100 %，目标域全是 50 %；6 个划分都没有任何记录同时出现在 T_adapt 和 T_eval；fold b 正好是 fold a 反过来；每个目标安装 ≥ 2 条记录，每类两边都有窗口。
- E 标签：只在已知类；正好 10 %；两类相等；每个安装的数量与规则一致；与固定种子的选择一致；目标域没有标签；有标签集合在组合之间嵌套。
- F 75 %：所有 npz 字符串数组、json、tsv、md、txt 中都没有 75 % 的路径或域值；所有原始路径都符合 100 / 50 的固定格式。
- G 交付：分卷都小于 45 MB，分卷和合并文件的 sha256 正确，合并后的 float16 文件等于原文件转 float16。
- I `SHA256SUMS_cs_v1.txt` 中 40 个文件的 sha256 全部正确。
- H 确定性：从缓存连续重新生成两次（池、6 个划分、交付分卷等 26 个文件），sha256 与本数据包逐个相同。
- 反向测试：故意把 C1_folda 的一个 T_adapt 窗口改到 T_eval，核对脚本报出 3 项失败（记录跨边、fold b 不再是反转、交付副本不一致），之后已恢复原文件并核对 sha256。

### 9.4 sha256
| 文件 | 字节 | sha256 |
|---|---|---|
| pool_cs_v1.npz | 169,229,288 | `9aeccf5443890a3d6f44bd404785be25e968a8af773a6ad73e5bd3cbe0a8a4c1` |
| pool_cs_v1.json | 26,249 | `99e30957798fe4bd827d167b952e6e3a1b468a71edfe5ca4ec8c557517d1773b` |
| splits/cs_C1_folda.npz | 148,066,567 | `dbae16f4fd44d55cc09517580dd2c2aca37800dc2f1f288debe4c164d3f15246` |
| splits/cs_C1_foldb.npz | 148,066,567 | `cbef511aa16a9a051e07a6a7ed8b0e081eefa7c0e18fb0143f80d0b321aa3d3b` |
| splits/cs_C2_folda.npz | 148,066,567 | `2d5c14bba9ee43da95d8a2cfd54bbb58e8c1cf04a95d153136ca5df616bc8072` |
| splits/cs_C2_foldb.npz | 148,066,567 | `b73be8eb5d8ff1750cae1e1437ad093dd23c31473ce53e834fc18719a97c693f` |
| splits/cs_C3_folda.npz | 137,490,887 | `a035a9ce70552c7f10ec20d4978c04cd8bbad620942868a4bde787d65cd932ce` |
| splits/cs_C3_foldb.npz | 137,490,887 | `fc7d69854b0ef483af7a7e23f0b3cc57c52bf3e1b304e92429a4f8176467f6c0` |
| splits/split_assignment_cs_v1.tsv | 501,905 | `9d0e03589c9962999d1c4649e2deba4842f876442ead66af495f82e47ce6b0ae` |
| splits/splits_cs_v1.json | 10,660 | `380d14de931a929852aa9d4961d2f738b7efcb0ee8345955c52f5a4b3d3c0f46` |
| raw_cache/manifest_raw_cache_cs_v1.json | 303,459 | `9a00f20bb045da981aa4529f6fa9ac3ee4730a84578e044a5a42101b1c5f141d` |
| phase_check_cs_v1.json | 37,105 | `85b8dc99cb26e430b20fede02de5b10cb6b012a821fa29dce2949015d0e6ccec` |
| delivery/parts_sha256_cs_v1.json | 5,087 | `3c3ee9eb9aede89f260a91cc557f71467a954786a49a89f941c38ae9cd1bac97` |
| delivery/merge_cs_v1.py | 2,068 | `668fcf48e3fbd68ddc26a82f7a7870b2873a2f7a841767a16aae270c64de9969` |
| delivery/parts/pool_cs_v1_f16.npz.part00 | 41,943,040 | `29600f0cf55d40235b72658d6e3c9ae228d2c12eb2d0d3d47949704aab3b83bf` |
| delivery/parts/pool_cs_v1_f16.npz.part01 | 41,943,040 | `a55958913d9efa2989ee28af6c6174c731793c4d7d281fcc4ba11f59ea4b3979` |
| delivery/parts/pool_cs_v1_f16.npz.part02 | 1,457,128 | `1b188cccf3eff5716f089cefe5cdd0143017f1b90c3fab16b9c75961e924180f` |
| delivery/parts/cs_C1_folda_f16.npz.part00 | 41,943,040 | `5b9cbef24a84611a52821fc1dcd48df77c97a4019c919682b357138a5ed04db3` |
| delivery/parts/cs_C1_folda_f16.npz.part01 | 32,723,207 | `14cddcc88315c352dc577e734b06cbaa5a2f981c2e2d8842736bfba3a7faf791` |
| delivery/parts/cs_C1_foldb_f16.npz.part00 | 41,943,040 | `5b9cbef24a84611a52821fc1dcd48df77c97a4019c919682b357138a5ed04db3` |
| delivery/parts/cs_C1_foldb_f16.npz.part01 | 32,723,207 | `4f57de2c0a8d3c6986d39c2dc7e7949d0b989f383b3247ab733391e6c2d5ad1e` |
| delivery/parts/cs_C2_folda_f16.npz.part00 | 41,943,040 | `e1cc77adc76c8d323ea240ef5e63ef78b592cbea7eca31d0e6edf8612f24f706` |
| delivery/parts/cs_C2_folda_f16.npz.part01 | 32,723,207 | `03ba9f4dc990aabec6ad9aa1880fdef89ac5c6d51ff416c334b15f73e4fa839d` |
| delivery/parts/cs_C2_foldb_f16.npz.part00 | 41,943,040 | `e1cc77adc76c8d323ea240ef5e63ef78b592cbea7eca31d0e6edf8612f24f706` |
| delivery/parts/cs_C2_foldb_f16.npz.part01 | 32,723,207 | `646679686ff830d60da2c3234cd292371b5841fe26a4f781c58660f1ea8670cb` |
| delivery/parts/cs_C3_folda_f16.npz.part00 | 41,943,040 | `fd583f0ca67017eb15b73e64d4ad4bdf415e00b0211488289e4f8b83c9fce23e` |
| delivery/parts/cs_C3_folda_f16.npz.part01 | 27,390,407 | `a20212d011451e22851058312b884363c0d0e61f45f8df0eccaf66459a9accd1` |
| delivery/parts/cs_C3_foldb_f16.npz.part00 | 41,943,040 | `fd583f0ca67017eb15b73e64d4ad4bdf415e00b0211488289e4f8b83c9fce23e` |
| delivery/parts/cs_C3_foldb_f16.npz.part01 | 27,390,407 | `53ebfe04ee289f66582cee3a7b19b022a2a152aabd1fe6128660f2fe7dc8cc77` |
| tools/common_cs_v1.py | 3,766 | `22101a9c5ece07cf902c903e121461f825b83548baa2a06ebca13475743709df` |
| tools/build_raw_cache_cs_v1.py | 5,924 | `8e700d5c726df483176799c8f6be7693d35a11616b5a4728a5982278d4b457ce` |
| tools/phase_check_cs_v1.py | 5,332 | `4a0c6ab837b78a4afe158340f43622032e8a0c061f01b3575d657bb30c30b99d` |
| tools/make_pool_cs_v1.py | 4,892 | `1fc21bbca28ba1c2d5658d9181f205b47a26ecf02f76b240c94d08deb774cbd0` |
| tools/make_splits_cs_v1.py | 7,368 | `95e77bd9016a640f263895e0b8500613c2959085360ec6eb6016421705025edd` |
| tools/make_delivery_cs_v1.py | 2,718 | `ea17a7a51318b0b3b46b94fc310c2eebc92d427e8f12a5c23bd4a28186203ed0` |
| tools/verify_cs_v1.py | 17,776 | `99fe41b594c36a0d22c0bc16a9d383f74158186ea2e59e265592d6fceea8ed4a` |

划分的 fold a 和 fold b 第一个分卷 sha256 相同，这是正常的：分卷 00 只包含两折完全相同的源域数组。754 个缓存列文件的 sha256 在 `raw_cache/manifest_raw_cache_cs_v1.json`。`SHA256SUMS_cs_v1.txt` 列出包括本文件在内的所有文件（缓存列文件除外）。

## 10. 与 75 % 封存的关系
- 没有解压、列出、打开或读取 75 % 转速的任何内容；没有接触 raw-bruinsma 下的 75 % 封存文件夹及其清单。
- 每次解压都写明 4 个完整的 100 % 或 50 % 文件名，不用通配符，并加 `-r-`；脚本只能从 100 和 50 拼路径，凡是含 75 % 路径的请求都会直接退出；解压后核对落盘文件正好是请求的 4 个。
- 没有对压缩包做全量列目录。确认文件名时用的是已有的 `inner_names.txt`，并先过滤掉所有含 75 的行。
- 说明一个技术细节：7z 压缩包是固实压缩，解压一个文件时 7zz 会在内存里解码它所在的整个数据块（第一次手动试解压时 7zz 输出 "Files: 24"，指这个块里的文件数）。这些数据不写到磁盘，也不交给任何程序；我不知道这个块里有哪些文件，也没有去查（查就要列出压缩包目录）。实际写到磁盘上的只有请求的 4 个文件，并且解析后立刻删除。
- 封存文件夹只在列出 raw-bruinsma 目录时看到了名字，没有进入或读取。
- 核对脚本检查 F1 确认：窗口池、划分、缓存清单和所有文本文件里都没有 75 % 的路径或域值，缓存里只有 100 和 50 两个域。
- 测量总表（xlsx）本次没有打开；"同一次安装依次在三个转速下测量"引用的是之前的核对文档 `/projects/sandbox/.work/pub50/50转速数据核对.md` 第 6 节。
