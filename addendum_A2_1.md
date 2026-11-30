# 预注册附录 A2.1：E2、E3、E4 的冻结规格，A2 中"在 A2.1 记录"项的官方代码核对，超参数选取协议

所属：`prereg-da-v1`，接在 A2 之后。草稿（只含公式与规格，代码尚未写）已于提交 `266b229` 本地提交。**本版为最终版**：代码已写完并冻结，第 10、11 节补入 sha256 与沙箱测试结果，第 9 节列出草稿之后的全部偏离，第 12 节列出待用户回答的问题。第一个新方法或基线运行（含超参数选取运行）之前必须推送本版，并补入用户 GPU 上的 E0 回归结果。草稿中的冻结数值没有任何改动。

**修订（审查 v1 之后）**：最终版提交 `b7016cd` 之后，对代码做了审查 v1 要求的修改（第 9 节 X25 到 X30）：测试补强、`X_val` 读取的措辞更正、日志不缓冲、选取缓存带运行签名、结果已写出但检查失败时的处理、E2/E3/E4 真实运行必须带超参数。没有任何冻结数值、公式、调度或训练逻辑的改动；第 10、11 节已按新文件重写。本修订是新的本地提交，不是对 `b7016cd` 的修改。

## 0. 状态与时间线
| 项目 | 内容 |
|---|---|
| E0、E0′ | 36 个运行的结果已存在：`da1-results/summary_da1.csv`，sha256 `5429d257f56a0fb41034b2d6657de32ff5d6ce821cfd154a432b7d26b4ac1740`（A2 第 0 节） |
| E2、E3、E4 | **没有任何运行结果**（含超参数选取运行）。草稿时代码尚未编写；最终版时代码已写完、冻结（第 10 节），仍未运行 |
| TRAILER、NCDLR、OVANet | **没有任何运行结果**，包括超参数选取运行。草稿时代码尚未编写；最终版时代码已写完、冻结，仍未运行 |
| 本草稿 | 在上述任何代码和运行之前写成并本地提交 |

E0、E0′ 的结果是本草稿之前已经看到的（A2 第 1 节已声明）。本草稿的所有数值（ε、ρ、f、τ 网格、γ 网格、分位数网格、步数）都不是看了 E0、E0′ 的数值之后调的：它们来自预注册、A1、A2、设计文档，或下面写明的官方代码。

## 1. 用户的五项决定
1. 不另行移植 GCD 式基线，由 E0′ 代表（A2 第 2 节维持）。
2. E2（无阶段 ②）总共跑 1500 步，与 E3、E4 预算相同：全程只有"阶段 ① 的损失"（BYOL 加上有标签窗口对 K 个 ETF 向量的交叉熵），无门控，无 `L_ta`、`L_unk`。cosine 周期 1500。
3. E4 的放宽均衡分配采用 KL 松弛形式（第 3 节）。
4. 编码器输出 64 维；d = 128 来自 ETF 头（Linear 64→128、ReLU、Linear 128→128，再 L2 归一化）；ETF 在 128 维空间。
5. 官方代码核对（第 6 节）。

## 2. 网络、损失、调度（E2、E3、E4）
**编码器**：`SpecEnc`（`--input spec --norm window`），输出 64 维，与 E0 使用同一个函数和同一随机初始化流程。

**ETF 头 g**：Linear(64,128)、ReLU、Linear(128,128)，输出 z 为 L2 归一化。`logits_k = cos(z, e_k) / τ`。

**ETF**：`make_etf(K, d=128, seed=0)`。`M = sqrt(K/(K-1)) · U · (I − 11ᵀ/K)`，U 为 d×K 列正交矩阵（对 `numpy.random.default_rng(0)` 生成的高斯矩阵做 QR），各列再 L2 归一化。注册为不训练的 buffer。

| 方法 | K | 已知类向量 | 未知槽 |
|---|---|---|---|
| E2、E4 | 5 | 第 0、1 个 | 第 2、3、4 个（3 个） |
| E3 | 3 | 第 0、1 个 | 第 2 个（1 个） |

两两余弦 = −1/(K−1)，容差 1e-6（单元测试检查）。

**BYOL 分支**（设计文档 v2 第 2 节）：投影 MLP 64→256→128，预测 MLP 128→256→128；目标网络 = 编码器加投影的 EMA（系数 0.99）；与 ETF 头互相独立。BYOL 损失 = 两个方向的 (2 − 2cos) 之和的平均。两个视图都用强视图参数 `p`（shift 256、scale 0.2、noise 0.1、mask 0.10）。批 128 = 32 有标签 + 96 无标签（A1 第 4 节）；无标签池 = 源域无标签窗口 ∪ T_adapt；BYOL 对批内全部 128 个窗口计算。

**阶段 ①（步 0 到 299）**：`L = L_BYOL + L_src`。`L_src` = 有标签窗口（`p` 视图之一）对 K 个 ETF 向量的交叉熵（logits/τ）。

**阶段 ②（E3、E4，步 300 到 1499）**：`L = L_src + β(t)·(L_ta + L_unk) + γ·L_BYOL`；`β(t) = clip((t − 300)/200, 0, 1)`。保留**钩子** `extra_losses(batch_ctx) -> dict[str, tensor]`，默认返回空字典；L_new（A3）以后加在这里。**不实现、不注册 L_new。**

**E2**：全程 1500 步都是阶段 ① 的损失（`L_BYOL + L_src`），无门控，无阶段 ②。

**优化器与调度**：Adam，学习率 1e-3，权重衰减 1e-4，参数 = 编码器 + ETF 头 + BYOL 投影 + 预测；`CosineAnnealingLR` 周期 1500 步；批次随机数种子 `seed + 10000`；有标签抽样 = `balanced_labels`（原样，同样的两个键，同种子，限源域行）。

**弱视图 `WEAK_P`**：shift 64、scale 0.05、noise 0.02、mask 0。门控和分配打分使用。

**刷新**：步 300、400、…、1400 各一次（共 12 次）。对全部无标签池窗口（源域无标签 + T_adapt）和有标签窗口，用弱视图算 z（`torch.no_grad`，`eval` 模式 BN，弱增强的 generator 种子固定为 `seed + 30000 + step`）。

**E3 与 E4 的差别只有三项**：K（3 对 5）、未知分配（E3 无分配，所有可靠未知窗口都拟合唯一的未知槽）、推理主规则（第 5 节）。强视图、门控、γ、τ、分位数完全相同。

**超参数 (τ, γ, (q_hi, q_lo))**：由 `select_hparams_etf.py` 选取（第 7 节）。E2、E3、E4 共用选出的 τ。E2 没有 γ，分位数只在推理的 t_guard 用 q_hi。

## 3. KL 松弛均衡分配（E4 的核心）
**输入**：弱视图下被判为"可靠未知"的 n 个窗口，对 3 个未知槽的余弦矩阵 `S ∈ R^{n×3}`，`S_ik = cos(z_i, e_{2+k})`。

**问题（P）**

```
min_{Q >= 0}   <Q, -S> - eps * H(Q) + rho * KL(c || b)
约束:  Q 1 = (1/n) 1          (每个窗口总质量严格为 1/n)
       c = Q^T 1               (各槽质量占比, sum c = 1)
       c_k >= f                (每槽最低占比, 硬约束)
H(Q) = - sum_ik Q_ik (log Q_ik - 1)
b = (1/3, 1/3, 1/3)
KL(c || b) = sum_k c_k log(c_k / b_k)
```

**冻结数值**：ε = 0.05（与 TRAILER、NCDLR 官方一致）；ρ = 0.1；φ = ρ/(ρ + ε) = 2/3；f = 0.1（预注册第 3 节"每个槽最低占比 10 %"）。三者**都不调**（没有未知类标签可用，预注册第 7 节第 5 条）。

**求解**（对数域，float64，交替缩放）。令 `logK_ik = S_ik / ε`；对偶变量 `g_k`（初值 0）。重复：
1. 行更新：`f_i = −log n − logsumexp_k(logK_ik + g_k)`。
2. 列质量：`a_k = logsumexp_i(f_i + logK_ik)`（即 `log (Kᵀu)_k`，不含 g）。
3. 列更新：`g_unc,k = φ·(log b_k − a_k)`；对应质量 `c_unc,k = exp(g_unc,k + a_k)`；若 `c_unc,k < f`，则 `g_k = log f − a_k`（下限起作用），否则 `g_k = g_unc,k`。
4. 停止：`max_k |g_k(新) − g_k(旧)| < 1e-6`，或达到 200 次迭代。

结束后做一次行更新，`Q_ik = exp(f_i + logK_ik + g_k)`；软目标 `q_i = Q_i· / Σ_k Q_ik`（行归一化）；槽占比 `c_k = Σ_i Q_ik`（`Σ c = 1`）。

**推导**：无下限时一阶条件为 `ε·g_k = −ρ·log(c_k / b_k)`，且 `c_k = exp(g_k + a_k)`，联立得 `g_k = φ(log b_k − a_k)`；下限激活时 `c_k = f`。ρ → ∞（φ → 1）且 f = 0 时退化为严格均分的 Sinkhorn-Knopp。

**数值保护**：全部在对数域；float64；S 取值在 [−1, 1]，ε = 0.05 时 `logK ∈ [−20, 20]`，不溢出。迭代中出现 nan / inf 直接抛 `FloatingPointError`（批处理记为技术性失败，不吞掉）。3f ≤ 1 的前置检查。**n < 12 时本次刷新不做分配**，`L_unk` 对应项为 0，并在日志与结果里记录 `skipped_assign_n = n`。

**使用**：分配在每次刷新时对整个"可靠未知"集合做一次（不是批内）；软目标 `q_i` 存起来供其后 100 步使用。`L_unk` = 软标签交叉熵（对 5 个 logits 的 log-softmax，目标在 3 个未知槽上为 `q_i`，已知位置为 0），按槽均衡加权：`w_i = Σ_k q_ik·(1/3)/c_k`，再除以所有可靠未知窗口 w 的均值（使均值为 1）。硬标签（argmax）只用于日志：每次刷新记录各槽的软质量 `c_k`、硬计数、对 `yu` 的纯度（键名带 `_EVAL_ONLY`）。

**E3**：没有分配；`L_unk` 为对唯一未知槽（第 3 个向量，K = 3）的交叉熵，权重 1。

**单元测试要求**
1. 行和 = 1/n（1e-9）。
2. 列质量 ≥ f − 1e-6。
3. 偏斜输入（所有行偏好槽 0）时 c ≈ (0.8, 0.1, 0.1)，下限起作用。
4. ρ = 1e6、f = 0 时 c ≈ (1/3, 1/3, 1/3)（1e-3）。
5. f = 0 且 ρ 取冻结值时的最优性残差：把 Q 在可行集内做随机小扰动，目标函数不下降。
6. 迭代次数 ≤ 200。
7. 注入 nan 时抛错。

## 4. 门控（E3、E4；E2 只在推理用）
**分数**：`s(x) = max_{c ∈ 已知} cos(z_w(x), μ_c)`。`μ_c` = 有标签窗口中类 c 的 `z_w` 均值再 L2 归一化（`z_w` 为弱视图的 z）。

**偏离（已知，列入第 9 节）**：设计文档 v2 与预注册第 3 节写的是"对已知原型（ETF 向量）的最大余弦，按留一安装校准"。固定 ETF 的原型无法在不重训的情况下做留一安装：有标签窗口已被交叉熵拟合到自己的 ETF 向量，样本内余弦偏高，由此得到的 `t_lo` 会把新安装的已知窗口大量判成"可靠未知"。因此本实现采用 v20 已知守卫（`m2_paderborn_kr.py` 第 1261 到 1280 行）同一类做法：分数用有标签窗口的类中心；校准时每个有标签窗口只能和**其他安装**的同类有标签窗口的中心比较（分组键 `train_installation`）。某窗口所在类若只有一个源安装（C3 的软脚），则该窗口不进入校准集（日志记录个数）；校准窗口少于 16 个则抛错（技术性失败）。运行时的分数与校准分数是同一个函数，只是参考集不同。ETF 最大余弦作为诊断量（`s_etf`）一并记录，不参与决定。

**阈值**：`t_hi`、`t_lo` = 校准分数的 `q_hi`、`q_lo` 分位数（`numpy.quantile`，线性插值）。网格 (5 %, 1 %)、(10 %, 2 %)。

**分组**（刷新时对弱视图）：
- 可靠已知：`s ≥ t_hi`，且强视图的已知类 argmax（按类中心余弦）与弱视图一致。
- 可靠未知：`s_w < t_lo` 且强视图 `s_s < t_lo`。
- 其余为不确定。

强视图的使用顺序：先由弱视图得到临时分组，按该分组的 κ 生成强视图（第三章模块，A1 第 5 节），再算一致性；不一致的降为不确定。

**第三章强视图（E3、E4 相同）**：沿用 A1 第 5 节。κ = 1.0 / 0.625 / 0.25（可靠已知 / 可靠未知 / 不确定）；`prepare_nuisance` 的统计由有标签已知窗口、`--record-key train_installation` 得到；保真阈值 `tau_lsd`；失败退回弱视图；强视图 = 模块输出再做一次 `vectorized_aug(x, p)`（A1 第 4 节）。VMD 库为池级 `pool_motor2_100_ch1245_vmd.npy`（sha256 `0170fc642b940d05cc53f657f4bd546f6c24c4f1426c80f4063880e7710d41f8`）及其 json，按 `train_pool_index`、`val_pool_index` 取行。T_adapt 窗口取 `val_pool_index` 中 `val_part == 0` 的行；**T_eval 的行绝不读取**。

**推理阈值**：`t_guard = t_hi`（不新增自由参数）。

## 5. 推理与输出
**每个 T_eval 窗口**：z = 弱处理（无增强）的 ETF 头输出。`s(x) ≥ t_guard` 为已知，类 = `argmax_{c ∈ 已知} cos(z, e_c)`；否则"被拒绝"。

**主规则**
- E4：被拒绝 → 最近未知槽（`argmax_{k ∈ 未知槽} cos(z, e_k)`）→ 簇号 2 + k。
- E3、E2：被拒绝 → `da_common.kmeans_unknown`。用 T_adapt 被拒绝窗口的 z 拟合 k-means（k = 3，`n_init = 10`，`random_state = seed`，特征 L2 归一化），中心用到 T_eval 被拒绝窗口，簇号 2 + j。OVANet 调用同一函数（A2 第 5.2 节）。

**次要规则**：E4 同时输出 k-means 规则的结果；E2 同时输出最近未知槽。字段命名：`rule_nearest_slot`、`rule_kmeans`。T_adapt 被拒绝窗口少于 3 个时，该规则的未知聚类准确率记 nan，记录原因，不算无效运行。

**评估**：把簇号换成"≥ 2 即未知"，调用 `KR.openset_metrics` 与 `cluster_acc(..., True)`，只用 T_eval（`val_part == 1`）。输出文件沿用 `results_exp2.json` 的字段（`n_val`、`n_unlabeled`、`openset.V`、`M2_GCD+半监督KMeans.V`），使 `summarize_da1.py` 的读取方式可用；新增 `da_v2` 块（method、hparams、次要规则的指标、刷新日志、skip 记录、代码 sha256）。主规则写进 `openset` 与 `M2_GCD+半监督KMeans` 两个块。

**无泄漏**：T_eval 在最后一步（推理评估）之前不被使用，且最后一步只用其 `X_val` 的 `val_part == 1` 行。措辞更正（X25）：`bundle_from_npz` 为取 T_adapt 行会把整个 `X_val`、`y_val` 数组读进内存（npz 数组不能只读一部分），只保留 `val_part == 0` 的行后丢弃，T_eval 的行只经 `Bundle.load_eval()` 再次读出并使用。即"读入内存"发生在构造时，"使用"只发生在最后一步；`yu`（无标签窗口的真实标签，含 T_adapt）只写进带 `_EVAL_ONLY` 的诊断键。

**标签打乱检验**：把 T_adapt 的标签和 T_eval 的标签随机打乱，再把 T_eval 的特征行随机置换后，训练产物（刷新日志、最终 z 在 T_adapt 上的值、阈值、k-means 中心）逐元素相同；只有 T_eval 的指标会变。置换保持任何集合级统计量不变，所以另加一项检验（X26）：把 T_eval 的特征行整体换成不同的数据（另一类信号、不同尺度与均值）、标签换成随机标签，训练产物同样逐元素相同。

## 6. 官方代码核对（2026-11-30，网络可用）
- NCDLR 官方：`github.com/kleinzcy/NCDLR`，提交 `d972ff680515ea4c0fb0ce2f31fddc164d710944`。
- TRAILER 官方：`github.com/Justherozen/TRAILER`，提交 `d8b0d8932a90a56f22d7aef874b360e8d7ae75a1`。

A2 第 4 节写"官方代码未核对（未找到链接）"，现已找到并核对。处理原则：A2 写明"取论文值 / 以 A2.1 记录"的项目，采用官方值；A2 已有明确定义的项目，保持 A2，差异只在此记录。

### 6.1 TRAILER（`train_trailer.py`、`utils/losses.py`、`utils/sinkhorn_knopp.py`、`models/resnet_cifar.py`）
| 项目 | 官方 | 本实现 |
|---|---|---|
| α（批内平均概率的熵正则权重） | 预热 5，之后 1 | 预热（步 0 到 299）5，之后 1（采用官方，A2 写"论文值"） |
| 熵正则形式 | `KL(p̄ ‖ 均匀)`，p̄ = softmax(logits/0.3) 的批内均值（`entropy_q` = 0.3 作温度）；q 为 K 个类的均匀分布 | 同；0.3 固定不调；q 均匀（5 个槽） |
| 分类温度 τ | CIFAR-10 取 0.3，CIFAR-100 取 0.5 | 网格 {0.3, 0.1, 0.5}（A2 第 7 节） |
| vPU 损失 | `logsumexp(log p_u) − log n_u − mean(log p_l)`，p 为"正类"概率的对数；混合正则权重 0.03，Beta(0.3, 0.3)，对输入做线性混合，回归 `(log target − log p_mix)²`。辅助头 512→1000→1000→2（ReLU、LogSoftmax，输入为 detach 的骨干特征） | 同（A2 第 4 节第 5 项一致）。辅助头 64→256→256→2，输入为编码器输出的 detach |
| PU 判决与标签精炼 | `p_u / 上一轮 p_u 的最大值` > 0.5 判已知（只保留已知槽），< 0.5 判新（只保留新槽），预热结束后才启用 | 同；"一轮"= 100 步（与刷新间隔相同） |
| Sinkhorn | ε = 0.05，3 次，r 取均匀（imb_factor = 1），在 [有标签 ∪ 无标签] 的弱视图 logits 上做，取无标签部分 | 同（对批内 32 + 96 个弱视图 logits；A2 第 4 节"粗分配"） |
| 伪标签过滤 | 每类按置信度取前 ρ，ρ 从 0.3 到 0.9 在 epoch 15 到 30 间线性上升（共 200 轮） | A2：阶段 ② 内 R 线性 0.3 → 0.9；斜坡长度与官方不同，保持 A2 |
| `L_proto` 与 `L_ce` 的权重 | `(1−w)·L_proto + w·L_ce_unsup`，w 在 epoch 15 到 30 由 0 升到 1 | A2：λ 在阶段 ② 内由 1 降到 0，w = 1 − λ；保持 A2，差异记录 |
| `L_proto` 的原型 | 已知类 = ETF 向量；新类 = 本轮被选中窗口的 z 均值（归一化）；只作用于新类被选窗口 | 同；原型在每轮（100 步）末更新 |
| `L_con` | 官方 InfoNCE 温度 1.0（默认参数），独立对比头 | A2：温度 0.1；对比头 Linear(128,128)、ReLU、Linear(128,128)，输入 z，L2 归一化，只用于 `L_con` |
| 官方多出的项 | KNN 对比损失（权重 0.2 乘 w），A2 未列 | 不实现（A2 总损失里没有），记为偏离 |
| 优化器 | Adam 5e-4，余弦到 0.01 倍 | A2：Adam 1e-3，余弦 1500 步 |
| 视图 | 弱视图 Sinkhorn，强视图 CE | 同 |

### 6.2 NCDLR（`train.py`、`utils/sinkhorn_knopp.py`、`utils/sk_memory.py`、`config/cifar50_50.yaml`）
| 项目 | 官方 | 本实现 |
|---|---|---|
| 损失形式 | `mse(preds, targets) = mean(−Σ targets·preds)`（名字叫 mse，实际是 −⟨目标, 余弦⟩）；`L = (L_s + L_u)/2` | `L_s` 与 `L_u` 都用该形式；单位范数下与 MSE 差常数倍，A2 写"MSE"，等价记录；`L = L_s + L_u`（A2：α = 1），与官方差 1/2 因子，Adam 下无影响，记录 |
| 松弛 OT | ε = 0.05（cifar50_50）、3 次迭代、L = 10 次外层（`num_outer_iters`）、`lr_w` = 0.1（SGD，动量 0.99，梯度范数裁剪 1）、γ = 500、缓冲 J = 2048 | 同；`lr_w` = 0.1、动量 0.99、裁剪 1 采用官方（A2 未写） |
| w 的参数化 | `softmax(i/(K−1) · log σ(k))`，k 初值 5；正则 `γ·KL(w ‖ w0)`（此处为 A2 的写法；官方实际计算是 `KL(w0 ‖ w)/K`，见 X16，以 X16 为准），`w0 = softmax(−i/(K−1)·log(e^{−5}+1))` | 采用官方形式（A2 的 `τ^{−i/(K−1)}` 与此等价，τ = 1 + e^{−k}） |
| 排序 | 每次按缓冲区各原型质量降序重排行 | 同，与 A2 改动 3 一致 |
| 缓冲 | 保存 logits（余弦），首批重复填满 | 同（保存 5 个槽的余弦） |
| 目标 | 一个视图的 Q 监督另一个视图 | A2 改动 4：弱视图进缓冲算 Q，强视图算 `L_u`；保持 A2，记录 |
| 无标签数据 | 只含新类，OT 只在新类槽上 | A2 改动 2：5 个槽全部 |

### 6.3 OVANet
沿用 A2 第 5.2 节（已依据官方代码），本次不再核对。

## 7. 超参数选取协议（只用源域，不碰任何目标域 T_eval）
**伪目标划分**：对 C1、C2 的 fold1、fold3 各 2 次（共 8 个伪划分）。对每个已知类，源域有 2 个安装，按名称排序，第 r 次（r = 0, 1）以排序第 r 位的安装为伪目标、另一个为源。伪目标窗口按 `train_recording` 记录键（R1-merged 键）升序，排名偶数进伪 T_adapt，奇数进伪 T_eval（需至少 2 条记录，否则抛错）。伪源的有标签抽样仍用 `balanced_labels`（其余窗口无标签）。没有未知类窗口参与。

**E4 的 18 组**：顺序 τ ∈ (0.1, 0.07, 0.2)、γ ∈ (0.1, 0.05, 0.2)、(q_hi, q_lo) ∈ ((5,1), (10,2))（百分数）。按三重循环（τ 最外、分位数最内）编号 0 到 17；默认值 (0.1, 0.1, (5,1)) 编号 0。指标 = 伪 T_eval 上已知类逐类召回的平均（"已知"= `s ≥ t_guard` 且已知类 argmax 正确，被拒绝算错），对 8 个伪划分取平均，种子 0。取指标最高者；与最高者相差 ≤ 0.01 的组里取编号最小者。

**已知性质（先写下）**：伪目标没有未知窗口，分位数越小接受越多，指标系统性偏向 (5,1)。

**TRAILER**：τ ∈ (0.3, 0.1, 0.5)。指标 = 伪 T_eval 上"在 5 个 ETF 向量上取最近，落在自己类向量才算对"的已知类逐类召回平均；选取规则同上（相差 ≤ 0.01 取靠前者）。

**输出**：`hparams_E4.json`、`hparams_TRAILER.json`（含 8 个伪划分的逐项指标、代码 sha256）。选取后冻结，不得因主划分结果重选。

**隔离**：选取脚本不得读取任何主划分 `X_val` 中 `val_part == 1` 的行。单元测试：用只含伪划分的数据运行，主划分文件重命名后选取照常运行。

## 8. 运行、冻结与无效运行
1. **脚本检查**：运行脚本启动时核对全部代码文件的 sha256。`check_PASS.txt` 门（含全部代码文件 sha256）：任何文件变化后门失效。
2. **无效运行清单** `invalid_runs_A2_1.csv`：run tag、方法、划分、种子、代码 sha256、原因、日志路径、时间。技术性失败 = 异常退出、损失或特征 nan / inf、步数不足、结果缺失。**绝不因 H 低而重跑**。环境性中断最多重跑 1 次且记录。算法自身产生 nan 的运行不重跑。已完成的运行跳过。
3. 低 H、塌缩、全部判未知、全部判已知属于有效运行（与 A2 第 8 节一致）。
4. 汇总方式沿用 A2 第 8 节第 6 条（完全案例为主表，无效运行记 0 为敏感性分析）。
5. 本节取代 A2 第 8 节中的清单文件名 `invalid_runs_A2.csv`，新名为 `invalid_runs_A2_1.csv`，规则不变。

## 9. 偏离清单（相对预注册 README、A0、A0.1、A1、A1.1、A2）
| 编号 | 位置 | 原规定 | 本附录的处理 | 原因 |
|---|---|---|---|---|
| X1 | 预注册第 3 节、设计文档 v2 | 门控分数为对已知 ETF 原型的最大余弦，按留一安装校准 | 分数用有标签窗口的类中心，按其他安装的同类中心校准；ETF 最大余弦只作诊断 `s_etf`（第 4 节） | 固定 ETF 无法在不重训时留一安装；样本内余弦偏高 |
| X2 | A2 第 4 节 | TRAILER α 取论文值，官方代码未核对 | 采用官方：预热 5，之后 1（第 6.1 节） | 已核对官方代码 |
| X3 | A2 第 4 节 | TRAILER 的 `L_con` 温度 0.1 | 保持 A2；官方为 1.0，仅记录 | A2 已有明确定义 |
| X4 | A2 第 4 节 | TRAILER 总损失不含 KNN 对比项 | 保持；官方有 KNN 对比损失，不实现，记为偏离 | A2 已有明确定义 |
| X5 | A2 第 4 节 | TRAILER 的 R、λ 斜坡 | 保持 A2（阶段 ② 内线性）；官方斜坡短得多，仅记录 | 步数设定不同 |
| X6 | A2 第 5.1 节 | NCDLR 的 `L_s` 为 MSE，w 的形式 `τ^{−i/(K−1)}` | 采用官方形式（−⟨目标, 余弦⟩；softmax 参数化，等价）；补充官方 `lr_w`、动量、裁剪（第 6.2 节） | A2 未写这些数值；形式等价 |
| X7 | A2 第 5.1 节 | `L = L_s + α·L_u`，α = 1 | 保持；官方为二者之和除以 2，Adam 下无影响 | 仅记录 |
| X8 | 预注册第 3 节 | E2 的步数未规定 | 1500 步，全程阶段 ① 损失（第 1 节第 2 项） | 用户决定 |
| X9 | 预注册第 3 节 | 放宽均衡分配的数学形式未规定 | KL 松弛，数值冻结（第 3 节） | 用户决定 |
| X10 | A2 第 8 节 | `invalid_runs_A2.csv` | 改名 `invalid_runs_A2_1.csv`（第 8 节） | 统一文件名，覆盖 E2 到 E4 |
| X11 | A2 第 1、2 节 | 看到 E0、E0′ 结果之后不另移植 GCD 式 | 维持，不恢复 | 用户决定（第 1 节第 1 项） |
| X12 | 第 7 节 | 门控校准按安装留一 | 超参数选取的伪划分里，伪源每个类只剩 1 个安装，按安装留一会使校准集为空。伪划分的门控校准与第三章 `record-key` 改用 `train_recording`（留一记录）；主划分仍用 `train_installation` | 否则选取脚本必然报错；只影响选取，不影响主划分 |
| X13 | 第 2 节 | BYOL 投影、预测 MLP 的结构细节 | 规格未写归一化层：实现为 Linear-ReLU-Linear（无 BN）；BYOL 损失取两个方向的平均（0.5 乘以两项之和，再对批取平均）；目标网络为训练模式 BN | 规格只给了层宽和 EMA 系数 |
| X14 | 第 4、5 节 | 推理阈值的计算输入 | 最终推理时的类中心、校准分数、t_hi 用无增强的 z 重新计算（刷新时用弱视图）；运行时分数与校准分数仍是同一函数 | 第 5 节规定 T_eval 为无增强 |
| X15 | 第 2 节 | L_ta、L_unk 的定义 | L_ta = 可靠已知窗口的强视图对弱视图类中心 arg-max 伪标签的交叉熵（对 K 个 ETF 向量）；L_unk 对 E4 为软标签交叉熵（第 3 节），对 E3 为对唯一未知槽的交叉熵；两者在批内取成员均值，无成员时为 0 | 规格只给了名称与 E4 的加权，按设计文档 v2 第 58、59 行补全 |
| X16 | A2 第 5.1 节、A2.1 第 6 节 | NCDLR 正则写作 `γ·KL(w ‖ w0)` | 采用官方实际计算：`nn.KLDivLoss('batchmean')(log w, w0)` 作用在 K×1 张量上，等于 `KL(w0 ‖ w) / K`（方向相反且除以 K）。用官方 `Imbalanced_SinkhornKnopp`、`Balanced_sinkhorn`、`SKMemory` 在 CPU 上逐次对照，传输矩阵最大差为 0，learn_k 逐步相同 | 核对官方代码时发现 A2.1 第 6 节表中的写法与官方实际计算不一致，以官方为准 |
| X17 | A2 第 4 节、A2.1 第 6 节 | TRAILER 的批内细节未写 | (a) 有标签交叉熵作用于弱视图（官方）；(b) vPU 混合正则需要有标签与无标签数量相同，官方两者相等，本设定为 32 对 96，有标签窗口有放回抽成 96 个；混合目标取下限 1e-8；(c) 官方的"一轮"为遍历无标签集，本实现为 100 步，伪标签、类别分数、特征按池窗口记录，只对已被抽到的窗口做按类取前 R 与原型均值；一个批内重复抽到同一窗口时取最后一次；(d) R 在阶段 ② 的 12 个伪轮上由 0.3 线性升到 0.9（第 k 个伪轮 0.3 + 0.6·k/11），λ 按步由 1 线性降到 0；(e) 辅助 PU 头用预热中的所有步训练；PU 判决用上一伪轮的 `max p_pos` 归一化（官方） | 官方代码是按轮、按全体无标签集写的，本设定按步、按池写；其余与官方一致 |
| X18 | A2 第 5.1 节 | NCDLR 的视图与缓冲细节 | `L_s` 作用于有标签窗口的强视图；缓冲只含 96 个无标签窗口的弱视图余弦（有标签窗口不进最优传输，与官方一致，官方缓冲只含新类窗口）；强视图的 `L_u` 由弱视图缓冲的 Q 监督；缓冲首次填充取批次重复后截断到 J = 2048（官方要求批大小整除 J，96 不整除）；阶段 ① 的对比头与 TRAILER 同一结构 | A2 改动 4 已规定弱视图进缓冲、强视图算 `L_u`；其余是 96 与 2048 不整除所需的实现选择 |
| X19 | A2 第 5.2 节 | OVANet 的视图 | 源域（32 个有标签）与目标域（96 个无标签）都用强视图 `p`；G 对两部分分别前向（官方分别前向）；C1、C2 权重初始化 `normal(0, 0.1)`，C2 每步前做权重行归一化（官方）；官方没有弱、强视图之分 | 官方只有一种训练增强，取与 E0 训练一致的 `p` |
| X20 | 本实现 | 规格写基线文件为 `baselines_da2.py` | 文件名为 `baselines_da1.py`（与先写好的 `m2_da_v2.py`、`select_hparams_etf.py` 的调用接口一致）；基线不加载 VMD 库，运行器对基线忽略 `--vmd-bank` | 仅文件名，不影响方法 |
| X21 | A2 第 8 节第 1 条 | 清单文件名 `code_manifest_A2.json` | 文件名为 `code_manifest_A2_1.json`（由 `make_manifest.py` 生成）。清单除代码文件外还列出 `README.md` 与 `results_da1/summary_da1.csv`，不列出清单本身；清单本身的 sha256 记在第 10 节和 `check_PASS.txt` 里 | 与 A2.1 的文件名统一；README 与 E0、E0′ 输入也被冻结 |
| X22 | A2 第 7 节第 3 条 | 基线选取须在任何 E4 的 T_eval 结果之前完成 | 由脚本强制：`run_batch_etf.ps1` 在 `hparams_TRAILER.json`（非冒烟文件）不存在时拒绝运行。执行顺序：检查 → E4 选取 → TRAILER 选取 → E2/E3/E4 批处理 → 基线批处理 → 分析 | 规则不变，只是把它写进脚本，避免顺序出错 |
| X23 | 预注册第 6 节、A2 第 8 节第 6 条 | 自助法、配对计数、敏感性分析的实现细节未写 | `analyze_da2.py`：(a) 划分级差值 = 两方法各自对有效种子取均值后相减；自助法用 `numpy.random.default_rng(0)` 对 6 个划分有放回抽 10000 次，取差值均值的 2.5、97.5 百分位；(b) "更高" 为严格大于，只在两方法都有效的配对运行上计数，门槛 12 不随有效运行数缩放；(c) 未知聚类准确率为 nan 的运行（T_adapt 被拒绝窗口少于 3 个，第 5 节）在划分均值中跳过，在配对计数中不算"更高"，nan 配对个数单独报告；(d) 敏感性分析中，出现在 `invalid_runs_A2_1.csv` 且没有结果文件的运行，全部指标记 0（只解读 H；记 0 的"已知误判为未知"会显得偏好，不解读）；既不在清单里也没有结果的运行（批处理未跑完）不填补，报告为运行数不足；(e) 同一运行同时出现在 `summary_da1.csv` 与 `summary_da2.csv` 时以前者为准 | 用该实现复现了 A2 第 1 节的全部数值（第 11 节）；(c)(d)(e) 是规则未覆盖的情形，在看到任何 E2 到 E4、基线结果之前定下 |
| X24 | A2 第 9 节 | 比较行 | 除 A2 第 9 节的两组（E4 − 各基线、各基线 − E0′）及 P1、P2 外，另报告描述性行：E0′ − E0、E4[k-means 规则] − E0′、E4[k-means 规则] − E3、E3 − E0′、E2 − E0′，以及 fold1、fold3 分开的 H 均值；E2 的次要规则（最近未知槽）只进描述表 | 只增加描述，不做判定 |
| X25 | A2.1 第 5 节、`da_common.py` 文件头 | "T_eval 只在最后一步读取"，文件头写"除 `Bundle.load_eval()` 外没有任何代码读取 T_eval" | 措辞更正为"最后一步之前不使用"：`bundle_from_npz` 把整个 `X_val`、`y_val` 读进内存再切片（npz 数组无法部分读取，不改代码），T_eval 行只经 `load_eval()` 使用。`da_common.py`、`etf_da.py` 的注释与第 5 节同步更正 | 审查 v1 问题 5：原措辞字面上不成立；信息没有泄漏，更正的是说法 |
| X26 | 第 5 节、测试 | 泄漏检验只有行置换 | 新增"T_eval 整体换成不同数据"检验（e2、e3、e4 与三个基线）；新增默认配置检验（`EtfConfig()`：1500 步、预热 300、斜坡 200、刷新步 300 到 1400 共 12 个、K = 5/3、lr 1e-3、wd 1e-4）；第二阶段损失检验（β 斜坡、γ 乘 BYOL、手算的 E4 加权软交叉熵与 E3 单槽交叉熵、E2 不进入第二阶段）；推理规则检验（`s < t_guard` 为拒绝，边界值算接受；簇号 = n_known + 槽号）。为能单独检验，把 `run_etf` 里的 β、L_unk、损失组合、推理规则抽成 `etf_da.py` 的模块级函数（`phase2_beta`、`unknown_loss`、`compose_phase2_loss`、`is_rejected`、`infer_base`、`infer_nearest_slot`、`infer_kmeans`），算术与顺序不变 | 审查 v1 问题 1 到 4 |
| X27 | 第 7 节、`select_hparams_etf.py` | 选取缓存按网格序号与划分命名 | 每个缓存条目写入运行签名（sha256：方法、网格点、实际步数、冒烟标记、种子、VMD 库哈希、全部顶层 `.py` 的哈希）以及步数与冒烟标记；读到签名不符或没有签名的条目时抛 `stale or foreign cache entry`，不复用。冒烟或旧代码留下的缓存因此不会混入真实选取 | 审查 v1 问题 7。选取规则与网格不变 |
| X28 | 第 8 节、`da2_common.ps1` | 技术失败记入 `invalid_runs_A2_1.csv` | 失败发生在 `results_exp2.json` 已写出之后时（退出码非零、日志含非有限值、`check_run.py` 失败三种），除记录外，运行文件夹移到 `runs_paderborn\_failed\<标签>_attemptN`。这样 `Test-RunFinished`、`summarize_da2.py`（只读 `DA[12]_*`）、`analyze_da2.py` 不再把它当作完成，重跑不会撞上 `FileExistsError`。审查 v1 认为该状态难以出现，仍按一致的方式处理 | 审查 v1 问题 8；没有 pwsh，该 PowerShell 代码只做了文本检验 |
| X29 | `da2_common.ps1` | 未设置 Python 输出缓冲 | `Set-DaEnv` 设置 `$env:PYTHONUNBUFFERED = "1"`，重定向的日志逐行写出，README 的 `Get-Content -Wait` 监视可用，被强行终止时不丢缓冲 | 审查 v1 问题 6 |
| X30 | `m2_da_v2.py` | 只有 TRAILER 的真实运行要求 `--hparams` | e2、e3、e4 的真实运行（非 `--smoke-steps`）同样要求 `--hparams`，或显式的 `--tau`/`--gamma`/`--q-hi`/`--q-lo` 之一，否则退出并说明；内置默认值只用于冒烟。PS 脚本一直传 `hparams_E4.json`，行为不变 | 审查 v1 问题 9 |

## 10. 代码 sha256（最终版，冻结）
下表是 `code-da-v2` 交付文件夹（`code-da-v2.zip` 解压后）中全部文件的 sha256，与 `sha256sum` 的输出一致。前 34 个文件列在 `code_manifest_A2_1.json` 里，每个 `.ps1` 启动时逐个核对；任何一个不符，脚本拒绝运行。"状态"一栏：**未改动** = 与 code-da-v1 交付逐字节相同；**新增** = 本阶段新写。

| 文件 | 状态 | sha256 |
|---|---|---|
| `README.md` | 新增 | `bd65dd58fa5313328238dec4f87b4676c75ea17d42d2aa7779e6dd2399008950` |
| `analyze_da2.py` | 新增 | `5ed043cdd2f31b1933621f40f2e3cdee4e4e04dcf349c8b7373fbd0598fc30c5` |
| `baselines_da1.py` | 新增 | `9c049f95ce15b619077fe308a4bdc2d344427cf7c5d81e217f55411046df9896` |
| `check_regression.py` | 未改动 | `a63358e2a53f76c8522c33a78be8cd04fae562637b6be10db43d79228b773a39` |
| `check_run.py` | 新增 | `c854de4b01b9aaea583df9b852f2000eaf3703658bf1a59de0137e723f755749` |
| `compare_splits.py` | 未改动 | `5c2c50b8ab10b1565259e093525a8bb4f1cadba79e49826665fe7ffe545c9a75` |
| `da2_common.ps1` | 新增 | `b8ffa84c16a4f8c237eb392899729230762a5b4052425fb97dffa3ac9d856ea2` |
| `da_common.py` | 新增 | `f04306b97e2929495916669f32f538e3cc9617775e0ae1bee6817bee2b458138` |
| `etf_da.py` | 新增 | `9eae4ee0b48f9c816165f2744f90e4d14d8bd6133868d2fe9c3d3eae21bc6b64` |
| `gpu_runtime.py` | 未改动 | `ea887065b94e6c07692121bbd249012d36b808ebc914283050afc9d52d075046` |
| `kr_modules.py` | 未改动 | `7dfe0e59aed59963b03386fd78a0d00ef4966d2d776d6846112385f1b88a303f` |
| `m2_da_v2.py` | 新增 | `d2e75bc9026cd571108a869800b86ad715330c39db292e933a1d079cbbd6d48a` |
| `m2_paderborn_kr.py` | 未改动 | `e86d3c0e737616eeb948e59e7941b67c1c8514c6995af7f170fd2bc991383005` |
| `make_manifest.py` | 新增 | `3bb3c244f83f2b9c5bf81e5eee9f6e2fec73f8cf681e57cc9b94c9e5e50bbf40` |
| `results_da1/summary_da1.csv` | 新增（E0、E0′ 结果，与 `da1-results/summary_da1.csv` 相同） | `5429d257f56a0fb41034b2d6657de32ff5d6ce821cfd154a432b7d26b4ac1740` |
| `run_analysis_da2.ps1` | 新增 | `d1c58e331e0f3924ccfd99e41cda8a11c7cd6d8e6f026fce031c2c5ea74c999d` |
| `run_batch_baselines.ps1` | 新增 | `b6a4601619f4eadb32d0ace21d1e0d4b4c186cd32e3007d8f8194c5b9f972dca` |
| `run_batch_da1.ps1` | 未改动 | `9cfd11248a2b45e4f74f61ddcca8bbb7b9e535a567c9cbfd952db4a6b7f05ae0` |
| `run_batch_etf.ps1` | 新增 | `ce9017a1dfc6eab8035e0f63a0d106f3202b082533f80c3e44e52ab879b34f8a` |
| `run_check_da2.ps1` | 新增 | `d94ae5fbb8bf7db3b723e788b8465f1963b88178669911f63ce78d2669371f06` |
| `run_select_etf.ps1` | 新增 | `e11fbb1bb880de2ecdcd0920d76cefa6ee0fa8480c5d534a9b5c7a4cea7fa096` |
| `run_select_trailer.ps1` | 新增 | `141a30d2aaadc833af33383e54d04ce018cae876e20f38db06e805e12d7f68fa` |
| `select_hparams_etf.py` | 新增 | `97a4d217712b4f0eda7fd60ae0e3e4b8fcaf8495ae06c1c5222787a23a852926` |
| `summarize_da1.py` | 未改动 | `ae4be946d688d767d8d62e6f5482965f58da96c5a122b160e5b02c886f440f1e` |
| `summarize_da2.py` | 新增 | `546f270f640e760f4a7e172310dd534f9cb065cd13cfdf3289bfc47866d6fa38` |
| `tests/helpers_synth.py` | 新增 | `eb2ebf5c6b2b507e952ee45f07aa42852c839f0ae2a45a771252fbc1f872a3a2` |
| `tests/test_analysis.py` | 新增 | `ca2d913a203942c314f6cca353b568f181e26c3c3c4cd8fee50ff15ba881bf20` |
| `tests/test_baselines.py` | 新增 | `937f3e5cf27ceef5dddcf5aadab6f34b5022515366d789127da6ce3f406d3053` |
| `tests/test_da_common.py` | 新增 | `20b43e4fd02f357dfc779be8fef8e4585b278e22c46104d58d4fc07ba069faa2` |
| `tests/test_delivery.py` | 新增 | `776ae87b532015ccfcca1185046bd74c2560945801abbb9e9a7d2610b739f07f` |
| `tests/test_etf_da.py` | 新增 | `e68b4dec418ed4514d68e628e02b7bccd19a09e0c08cf04e89c85c2a200db95d` |
| `tests/test_integration.py` | 新增 | `827630a1a91fe20169fa7bf04954fcfb60a8b31ea2943b9c43008f39d13153f5` |
| `tests/test_select.py` | 新增 | `4265ced821e6430ee9bee2481f3531010775eeeac2fe40a7806e4adec1922e6d` |
| `verify_bytecode.py` | 未改动 | `8b7aaef8a23e1c41b3a502d1eec935b9fb3f13fb628aaa422b37a5d38e68bb1f` |
| `code_manifest_A2_1.json`（清单本身，不在清单内） | 新增 | `be6394e47e7725856f29f592bd8e25f7decf0d0423f6e128b6925c607c2597df` |
| `verify_log.txt`（不在清单内，核对记录） | 未改动 | `a1e55d043cdd4b603e42b80803dc84a6306f1ef7a4967599a2b3c2ae72514530` |
| `ref/gpu_runtime_original.cpython-311.pyc`（不在清单内，核对记录） | 未改动 | `88ad881580631f2f2f1b89d7dde0c7502c131425f2ca4e25919a26b0660516db` |

code-da-v1 中的 `run_regression_check.ps1` 与 `addendum_A1_1.md` 没有复制进来（回归检查由 `run_check_da2.ps1` 做）。代码文件里没有 L_new，也没有注册 L_new。

## 11. 回归、冒烟与测试结果（沙箱，最终版）
沙箱环境：Linux，Python 3.11，CPU 版 torch 2.15.0、scikit-learn 1.9.1、numpy 2.4.6、scipy 1.17.1，2 个线程；**没有 GPU，没有 PowerShell**。

| 项目 | 结果 |
|---|---|
| E0 回归（H = 0.694737） | **未检查，只能在用户的 GPU 上检查**。沙箱只证明 `m2_paderborn_kr.py`、`kr_modules.py`、`gpu_runtime.py` 与 code-da-v1 逐字节相同（上表），A1.1 的回归通过所依赖的代码没有变化。`run_check_da2.ps1` 第 3 步用同一命令（C1_fold1，种子 0，`--eval-part all`）重跑并以 0.694737 ± 0.005 判定；结果出来后补入本节再推送 |
| 单元测试 | `python -m unittest discover -s tests`：109 个测试全部通过（审查 v1 修订后、冻结清单写出之后的最后一次运行，0 个跳过，约 131 秒；修订前为 91 个） |
| 测试内容 | ETF 两两余弦（K = 3、5，d = 128）；KL 松弛分配第 3 节的 7 项检查；门控、留一安装校准、强视图一致性降级；k-means 规则的确定性与少于 3 个窗口的情形；伪目标划分只用源域数组（无 `X_val`、`val_*` 的文件也能运行）；选取规则、选取隔离（主划分文件改名后照常运行）与可续跑缓存；`extra_losses` 钩子默认为空；默认 1500 步调度与 12 个刷新步；第二阶段损失的组成（手算值与运行中的记录）；推理规则的方向与簇号；选取缓存签名不符时拒绝复用；E2/E3/E4 真实运行不带 `--hparams` 被拒绝；损失非有限时抛错、运行以非零状态退出；真实 C1_fold1 上 `balanced_labels` 与未改动脚本的 `labeled_idx` 相同（E0′，种子 0、1）；OVANet 的 `ova_loss`、`open_entropy` 与官方 `utils/loss.py` 的逐字拷贝在 1e-6 内一致，并与手算闭式值一致；分析脚本与 P1、P2 判定逻辑（合成数据上的通过与各条件不通过）；完全案例与敏感性分析；`results_exp2.json` 的汇总读取；交付检查（py_compile、`.ps1` 纯 ASCII 与括号配对、无 em dash、无 L_new、无 DataLoader、清单哈希与文件一致） |
| 各方法 40 步 CPU 冒烟（e2、e3、e4、trailer、ncdlr、ovanet） | 真实 C1_fold1 划分上全部正常结束（退出码 0，`check_run.py` OK，约 8 到 25 秒）；e3、e4 用测试中合成的 VMD 库。H 没有意义 |
| 标签打乱、T_eval 置换与替换的泄漏检验 | e2、e3、e4 与三个基线：打乱 T_adapt、T_eval 的标签并置换 T_eval 的特征行后（另有一项把 T_eval 特征整体换成不同数据、标签换成随机标签），刷新日志（去掉 `_EVAL_ONLY` 键）、T_adapt 上的最终 z、阈值、k-means 中心、`labeled_idx` 逐元素相同 |
| 官方代码对照（沙箱内手工，不随交付） | NCDLR 松弛最优传输与官方 `Imbalanced_SinkhornKnopp`、`Balanced_sinkhorn`、`SKMemory`：传输矩阵最大差 0；TRAILER Sinkhorn 与官方 `SinkhornKnopp`：最大差 3e-7 |
| 分析脚本复现 A2 第 1 节 | `analyze_da2.py` 在 `results_da1/summary_da1.csv`（sha256 `5429d257…`，脚本内核对）上输出：E0 H 0.651、E0′ H 0.665；已知准确率 0.830、0.775；未知召回 0.566、0.632；未知聚类准确率 0.424、0.500；E0′ − E0 的 H 差 +0.014，95 % 区间 [−0.041, +0.061]，18 个配对运行中 13 个更高。与 A2 第 1 节一致 |
| `.ps1` | 7 个新增或修改的 `.ps1` 与未改动的 `run_batch_da1.ps1`：纯 ASCII、括号配对、关键字符串存在。**没有在 PowerShell 中运行过**（沙箱没有 pwsh），包括写 `invalid_runs_A2_1.csv` 的代码 |
| 未能检查 | 任何 GPU 运行与 CUDA 路径；6 GB 显存是否够用；BelowNormal 优先级；真实 VMD 库（sha256 `0170fc64…`）的读取与哈希耗时；1500 步完整运行；选取的 144 + 24 个运行；全部运行时间 |

**到本版写成时，E2、E3、E4、TRAILER、NCDLR、OVANet 没有任何运行（包括超参数选取运行），也没有任何结果。** E0、E0′ 的 36 个运行结果是唯一已有的结果（第 0 节）。

## 12. 待用户回答的问题（开始阶段 (b)、(c) 之前）
1. **VMD 库的位置**：脚本默认 `D:\DCWRU_Data\Paderborn_Experiment\centrifugal\pool\pool_motor2_100_ch1245_vmd.npy`（及同名 `.json`）。这是根据数据包 README 推断的，未核对；请确认，或用 `-VmdBank` 指定。
2. **冻结数值 ε = 0.05、ρ = 0.1、f = 0.1** 不调（第 3 节）。请确认接受。
3. **门控偏离 X1**（类中心分数、按其他安装校准，ETF 最大余弦只作诊断）：这是对预注册第 3 节的实质偏离，请确认接受。
4. **分位数选取的偏向**：伪目标没有未知窗口，E4 的选取系统性偏向 (q_hi, q_lo) = (5, 1)；TRAILER 的 τ 也只按已知召回选。请确认接受，或现在（运行之前）另定规则。
5. **运行时间未测**：E4 选取 144 个 1500 步运行，TRAILER 选取 24 个，两个正式批处理各 54 个。请在第一个运行完成后报告它的秒数，以判断总时间是否可接受；如不可接受，只能在任何结果出现之前另写附录调整，不得事后改。
6. **NCDLR 正则方向 X16**：按官方实际计算 `KL(w0 ‖ w)/K`，与本附录第 6.2 节表中写的 `γ·KL(w ‖ w0)` 不同。请确认以官方为准。
7. **每个 E3、E4 运行都会重新计算 VMD 库的 sha256**：库有几 GB 时每个运行多出几十秒；若不可接受，需要在冻结前改代码（会改变本节哈希）。
8. **E0 回归**：在用户 GPU 上的 H 必须是 0.694737 ± 0.005；不通过则不开始任何运行，先排查。
9. **敏感性分析中无效运行的全部指标记 0（X23 (d)）、未知聚类准确率为 nan 的处理（X23 (c)）**：请确认。


## 13. 修订 A2.1-r2：Windows 上的单元测试清理错误（只改测试与 `VmdBank.close()`）
**发生了什么。** 用户在 Windows 10、Windows PowerShell 5.1、Python 3.11 上运行 `run_check_da2.ps1`：哈希核对通过，单元测试 109 个中出现 9 个错误，全部是 `PermissionError [WinError 32]`，发生在测试结束删除临时目录时（`with` 块退出或 `tearDownClass`）。断言本身都已执行。

**原因。** 测试在临时目录里写合成 VMD 库 `bank.npy`，`etf_da.VmdBank` 用 `np.load(..., mmap_mode='r')` 映射它。测试结束时映射仍在，Windows 不允许删除被映射的文件，Linux 允许，所以沙箱里通过。次要原因：部分测试里的 `np.load(*.npz)` 句柄也没有关闭。这是测试清理的问题，与训练结果无关；真实运行读取的 VMD 库在临时目录之外，脚本只删除或移动结果与日志文件夹，从不删除或覆盖被映射的文件（已逐项检查 `da_common.py`、`da2_common.ps1`、`run_check_da2.ps1`）。

**改了什么。**
1. `etf_da.py`：`VmdBank` 增加 `close()`（释放映射）和上下文管理器；不改变任何读取、哈希、计算。`rows()` 返回拷贝，所以没有视图越过映射。
2. 测试：`tests/helpers_synth.py` 新增 `TempDir`，在清理前检查 `/proc/self/fd` 与 `/proc/self/maps`，若临时目录下仍有打开或映射的文件就抛 `AssertionError`，在 Linux 上模拟 Windows 的规则（没有 `/proc` 时不检查）。所有用 `TemporaryDirectory` 的测试都改用它。用到 `VmdBank` 的测试在目录清理前关闭它（`ExitStack`、`tearDownClass`）；`np.load` 的 npz 改为 `with` 读取。新增 2 个测试（`TestWindowsFileRule`：未关闭的库被检出，关闭后通过）。没有删除或放宽任何断言。
3. `README.md`：文件夹与压缩包名改为 `code-da-v2-1`，加修订说明，测试数改为 111。
4. 没有改：`m2_paderborn_kr.py`、`kr_modules.py`、`gpu_runtime.py`（sha256 仍是 `e86d3c0e…`、`7dfe0e59…`、`ea887065…`），以及 `da_common.py`、`m2_da_v2.py`、`baselines_da1.py`、`select_hparams_etf.py` 和所有 .ps1。

**到本修订为止，E2、E3、E4、TRAILER、NCDLR、OVANet 没有任何运行（包括超参数选取和 E0 回归、冒烟），也没有任何结果。** 用户的检查在单元测试处停止。

**沙箱测试（CPU，torch 2.15.0、scikit-learn 1.9.1、numpy 2.4.6）：** `python -m unittest discover -s tests`：111 个测试全部通过，0 个跳过，约 135 秒。用修订前的方式（不关闭 `VmdBank`）检验，`TempDir` 会抛 `AssertionError` 并列出 `bank.npy`。没有在 Windows 上运行过。

**新的 sha256（`code-da-v2-1`，取代第 10 节中以下各行；表中未列出的文件与第 10 节相同）：**

| 文件 | 旧 sha256（第 10 节） | 新 sha256 |
|---|---|---|
| `README.md` | `bd65dd58fa5313328238dec4f87b4676c75ea17d42d2aa7779e6dd2399008950` | `7dbe82fd8560203a6dd8b8f324366e73f3de98026defa5debaa16be8bfd1ff63` |
| `etf_da.py` | `9eae4ee0b48f9c816165f2744f90e4d14d8bd6133868d2fe9c3d3eae21bc6b64` | `cb4c644baaf3fadacc093e9597c3ba77d5a860923aabb4f02d4c4c7154e25332` |
| `tests/helpers_synth.py` | `eb2ebf5c6b2b507e952ee45f07aa42852c839f0ae2a45a771252fbc1f872a3a2` | `24efe65f285df69235ebb8e03958a2b776c6ebf8cb63459d537f92714ab496a5` |
| `tests/test_analysis.py` | `ca2d913a203942c314f6cca353b568f181e26c3c3c4cd8fee50ff15ba881bf20` | `82cd47eeea1470cbe4bf742cca9bb53b52d17011599fd6dbf155ba67da26e260` |
| `tests/test_baselines.py` | `937f3e5cf27ceef5dddcf5aadab6f34b5022515366d789127da6ce3f406d3053` | `7e5c180f7d41ffba22b63f96df72d1e1435fff10aa1ad4a0db91f23bc3d94eff` |
| `tests/test_da_common.py` | `20b43e4fd02f357dfc779be8fef8e4585b278e22c46104d58d4fc07ba069faa2` | `b5b1a2409d68569c39f9a6d37c45cd782d1f9b382a9040e7edec0f7efbe674e9` |
| `tests/test_delivery.py` | `776ae87b532015ccfcca1185046bd74c2560945801abbb9e9a7d2610b739f07f` | `fcca8cd7913a4b37d40e7eef874b7f3a6e2111cf826dd4229a50281a98e7e965` |
| `tests/test_etf_da.py` | `e68b4dec418ed4514d68e628e02b7bccd19a09e0c08cf04e89c85c2a200db95d` | `ad569426bc86c83dfbe663d2c134156ea9ee93bc3c8fc433f65c23a4c2b89e1e` |
| `tests/test_integration.py` | `827630a1a91fe20169fa7bf04954fcfb60a8b31ea2943b9c43008f39d13153f5` | `b5ab35675b606c43d88f17191213c70966071c530e044a5c5ccaab46bf809f32` |
| `tests/test_select.py` | `4265ced821e6430ee9bee2481f3531010775eeeac2fe40a7806e4adec1922e6d` | `de69648b593c8297dc6704627c4f34244bb52eaa6ef8e5034024390b0d1ac29d` |
| `code_manifest_A2_1.json`（清单本身） | `be6394e47e7725856f29f592bd8e25f7decf0d0423f6e128b6925c607c2597df` | `9a11acea24e6d0603a015144e2ca9a0b2f83e1d434af2424f7662f65ab48984f` |

清单仍列出 34 个文件。第 11 节中的测试数 109 由本节的 111 取代。


## 14. 阶段 (a) 结果：用户机器上的检查通过（`run_check_da2.ps1`）
**时间与机器。** 用户本地时间 2026-11-30T13:08:27（E0 回归）和 2026-11-30T13:09:15（检查结束）；用户的 RTX 2060 机器，Windows PowerShell 5.1。代码为 `code-da-v2-1`（分支 `code-da-v2-1`）。

**结果（`check_PASS.txt`、`regression_result.txt`）。**
1. 哈希核对：清单 `code_manifest_A2_1.json` 的 sha256 为 `9a11acea24e6d0603a015144e2ca9a0b2f83e1d434af2424f7662f65ab48984f`，与第 13 节一致；`check_PASS.txt` 中的 34 个文件哈希与交付的清单逐项相同（已核对）。
2. 单元测试：111 个全部通过（Windows）。第 13 节的 `PermissionError [WinError 32]` 问题就此解决。
3. E0 回归：`DA2_REG_E0_C1_f1_seed0_all`，n_val=800，n_labeled=64，n_unlabeled=1376；known_acc=0.600000，unk_recall=0.825000，H=0.694737；目标 0.694737，容差 0.005，|dH|=0.000000（与 A1.1 完全相同）。数据 sha256 `cd9b1f679531ecd2786e85bc81633132c4fb05dd8e1c8ff97dcd28aa93c5b746`。结果：PASS。
4. 冒烟：E2、E3、E4、TRAILER、NCDLR、OVANet 各 40 步的 GPU 运行均通过。冒烟的 H 值没有意义，未查看，也不用于任何决定。

**状态。** 到本节为止，没有进行任何超参数选取，也没有任何正式批处理运行；除上述 E0 回归与冒烟外没有其他运行，也没有任何结果。

**下一步。** 本节推送之后，才可以开始阶段 (b1)（E4 超参数选取）和 (c1)（TRAILER 超参数选取）。本节推送之前，不进行任何选取或正式运行。
