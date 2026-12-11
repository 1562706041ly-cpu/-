# 查新报告：跨转速开放集域适应 + 未知类发现（离心泵）

检索日期：本会话（Crossref 实时核验）。检索工具：网页检索 64 条 + Crossref `query.bibliographic` 题名检索约 85 条；所有列出 DOI 均经 `https://api.crossref.org/works/<DOI>` 实际获取并核对题名、刊名/会议名、年份（见 §5）。
说明：
- 下文“做了什么”均为转述（非原文）。部分 Elsevier 论文 Crossref/OpenAlex/Semantic Scholar 均无摘要，标注为“仅核实题录”，其方法细节**需人工阅读全文确认**。
- 中科院分区：只对我有把握的期刊给出“据认知”分区，均需以最新《中科院期刊分区表》为准；其余写“分区待查”。
- 预印本（仅 arXiv/SSRN/OpenReview）标“预印本”，不计入可引用清单。

---

## 1. 结论摘要

| 创新点 | 判定 | 最接近工作与确切差异 |
|---|---|---|
| (i) 簇级已知/未知判定：能量距离 E(j,c) + 在目标簇上对 log e_j 做 Otsu + 多对一匹配 | **有相近工作但存在明确差异**（未检索到相同组合） | DCC（CVPR21）、CROW（ICML24）、Lin 等（IEEE IoT-J 2025）都是“先聚类再匹配”，但匹配依据是循环一致/最近邻共现/质心类，判定靠超参阈值或一致性分数；UniJDOT（IJCNN25）在目标 batch 上用 Otsu/Yen 自动阈值，但对象是**样本级最大概率**。未检索到“分布级能量距离 + 目标簇级 Otsu”的工作。 |
| (ii) 仅由源域标注数据导出合并阈值 ρ_s（各已知类 2-means 两半间能量距离最大值），平均链合并未知簇，自动得到未知类数 | **有相近工作但存在明确差异**（未检索到相同） | DCC 用域一致性分数搜索 K；GCD/DTC/AutoNovel 用标注数据估 K，但需要大量已知类且假设同域；G-means 用“2-means 分裂+正态检验”决定是否分裂；Székely–Rizzo(2005) 的能量层次聚类。差异：用源域已知类的“自分裂尺度”作为目标域未知簇合并的停止阈值，只需 2 个已知类即可。 |
| (iii) 物理特征（转速归一化阶次、包络、ISO 频带）实现跨转速不变 | **已有相同/大量相近工作**，不宜作为主创新点 | 计算阶次跟踪（Fyfe 1997）、包络分析（Randall 2011）为经典；PGDA-Net（Applied Sciences 2026）、IEEE TIE 2024 阶次网络、EiN 2026 等已将阶次/包络阶次特征用于跨工况 DA。差异仅在于用于“OSDA+未知类发现”和离心泵场景。 |
| (iv) 以簇级判定为 teacher 的伪标签监督对比预训练（3 轮迭代，与手工特征拼接） | **有相近工作但差异较小** | DeepCluster（k-means 伪标签迭代）、SpCL（簇伪标签+对比，DA）、AEI 2024（伪标签时频监督对比，变转速，闭集）、HyMOS（OSDA 中 SupCon）。差异：teacher 输出包含多个未知类簇，伪标签来自能量距离簇级判定；属于工程组合，新颖性弱。 |
| (v) 计划中的能量距离簇级分布对齐损失（拉近匹配簇-源类，推开未知簇与所有已知类及未知簇彼此） | **有相近工作但存在差异** | CAN/CDD（类内 MMD 最小、类间 MMD 最大）；DCC 在共有簇上用 CDD、私有簇用原型正则；Lin 等 IoT-J 2025 在故障诊断 UniDA 中用 CDD 对齐共有类。注意：能量距离等价于以距离诱导核的 MMD（Sejdinovic 2013），因此“换成能量距离”本身新颖性很弱；可主张的差异是**未知簇之间的分布级互斥项**以及**以 ρ_s 作为间隔**。 |

总体：未检索到与本方法整体流程相同的工作；离心泵跨转速 OSDA 且发现多个未知类的工作未检索到。最需在论文中正面对比的三篇：DCC（CVPR 2021）、CROW（ICML 2024）、Lin 等（IEEE IoT-J 2025，故障诊断中的簇匹配 UniDA）。另有两篇 2025–2026 期刊仅核实题录（RESS 2025 正交聚类 UniDA；Ocean Engineering 2026 簇匹配 UniDA），**务必人工读全文**确认是否也做多未知类发现。

---

## 2. 逐条对比表

### A. 簇级 / 先聚类后匹配的 OSDA / UniDA

| 论文 | 类型/期刊 | 年 | DOI / URL | Crossref | 做了什么（转述） | 与本方法差异 |
|---|---|---|---|---|---|---|
| Li et al., Domain Consensus Clustering for UniDA (DCC) | 会议 CVPR | 2021 | 10.1109/CVPR46437.2021.00963；https://openaccess.thecvf.com/content/CVPR2021/html/Li_Domain_Consensus_Clustering_for_Universal_Domain_Adaptation_CVPR_2021_paper.html | yes | 源/目标分别聚类，循环一致匹配找共有簇；用“域一致性分数”选目标簇数 K 并区分私有簇；共有簇用 CDD 对齐，私有簇加原型正则 | 匹配基于簇中心的循环最近邻，不是分布级距离；K 靠一致性分数搜索；无 Otsu；无源域导出合并阈值；深度端到端 |
| Chang et al., UniOT | 会议 NeurIPS | 2022 | 10.52202/068431-2140；https://proceedings.neurips.cc/paper_files/paper/2022/hash/bda6843dbbca0b09b8769122e0928fad-Abstract-Conference.html | yes | 用最优传输分配矩阵的统计量自适应检出共有样本，并用目标原型发现私有类，提出 H³-score | 样本-原型 OT，判定为样本级；私有类数由原型数量决定，没有基于源数据的合并阈值 |
| Wen & Brbić, CROW (Cross-domain Open-world Discovery) | 会议 ICML (PMLR 235) | 2024 | https://proceedings.mlr.press/v235/wen24b.html | 会议，无 DOI | 基础模型特征上 k-means（K=目标类总数，作为先验给定），用源样本-目标原型共现矩阵+阈值 τ 匹配，允许多对一，未匹配原型即新类，再微调 | **流程最像**（cluster-then-match、多对一）。差异：K 需已知；匹配用最近原型共现+固定 τ，非能量距离；无 Otsu；无未知簇合并/类数估计 |
| Pan et al., Exploring Category-Agnostic Clusters for OSDA (SE-CC) | 会议 CVPR | 2020 | 10.1109/CVPR42600.2020.01388 | yes | 对目标做类别无关聚类，作为自集成的结构约束 | 未知仍视为单一类；簇不用于已知/未知判定 |
| Qu et al., GLC | 会议 CVPR | 2023 | 10.1109/CVPR52729.2023.01917 | yes | 无源 UniDA：自适应 one-vs-all 全局聚类 + 局部 kNN 聚类区分已知/未知 | 单一 unknown 输出；无源；无分布距离 |
| Qu et al., GLC++ | 期刊 IEEE TPAMI（据认知 1 区） | 2025 | 10.1109/TPAMI.2025.3593669 | yes | GLC 扩展，加入对比亲和学习（据题名与 arXiv 摘要） | 无源设置；不估计未知类数；无源导出阈值 |
| Qu et al., LEAD | 会议 CVPR | 2024 | 10.1109/CVPR52733.2024.02202 | yes | 将特征分解为源已知/未知分量，用未知分量范数做样本级私有判定 | 样本级；单一 unknown |
| Saito & Saenko, OVANet | 会议 ICCV | 2021 | 10.1109/ICCV48922.2021.00887 | yes | one-vs-all 分类器，从源数据学习阈值再适配目标 | 阈值是源校准、样本级；与本方法“目标簇级 Otsu”正相反 |
| Zhu et al., UniAM | 会议 ICCV | 2023 | 10.1109/ICCV51070.2023.00642 | yes | ViT 注意力压缩匹配做 UniDA | 样本级；依赖 ViT |
| Lu et al., MLNet | 会议 AAAI | 2024 | 10.1609/aaai.v38i4.28182 | yes（Crossref 类型为 journal-article，实为 AAAI 会议论文集） | 邻域不变 + 闭/开集分类器互学习 | 样本级 OVA |
| Saito et al., DANCE | 会议 NeurIPS | 2020 | https://proceedings.neurips.cc/paper/2020/hash/bb7946e7d85c81a9e69fee1cea4a087c-Abstract.html | 会议，无 DOI | 邻域聚类自监督 + 熵分离（固定阈值） | 固定熵阈值、样本级 |
| You et al., UAN | 会议 CVPR | 2019 | 10.1109/CVPR.2019.00283 | yes | 样本级可迁移性准则 | 样本级、单一 unknown |
| Kong et al., Unknown-Aware Graph Regularization (UAG) | 会议 AAAI | 2024 | 10.1609/aaai.v38i12.29227 | yes | 开集半监督学习中处理相关离群点的图正则 | 非跨域；不做未知类发现 |
| Ru et al.(TMM), Imbalanced OSDA via Moving-threshold Estimation | 期刊 IEEE TMM（据认知 1 区） | 2024 | 10.1109/TMM.2023.3297768 | yes | 未知感知目标聚类 + 移动阈值估计（据 arXiv 摘要） | 阈值样本级；单一 unknown |
| ABC: Adapt via Bayesian Nonparametric Clustering | 预印本（OpenReview，归属未核实） | – | https://openreview.net/forum?id=J5B4yt7C37 | 不适用 | 无源设置下用引导式贝叶斯非参聚类，对未知类细粒度分类，无需预知未知类数 | **思想相近（自动定未知类数）**，但为预印本，不计为可引；用 DP 类先验而非源导出阈值 |

### B. 故障诊断中的 OSDA / UniDA / 未知故障发现（2021–2026）

| 论文 | 类型/期刊 | 年 | DOI | Crossref | 做了什么 | 与本方法差异 |
|---|---|---|---|---|---|---|
| Lin, Guo, Zhao, Zhang et al., A UniDA Method With Cluster Matching for Machinery Fault Diagnosis | 期刊 IEEE IoT-J（据认知 1 区） | 2025 | 10.1109/JIOT.2024.3496928 | yes | 基于密度信息聚类；类别级与样本级循环匹配识别目标潜在未知类；共有类用 CDD 对齐；源域 EVT 模型过滤误聚样本（行星齿轮箱、双转子发动机） | **故障领域最接近**。差异：匹配为循环一致（DCC 式），非分布级能量距离；未见 Otsu；EVT 为源校准样本级；未见源导出的未知簇合并阈值（需读全文确认是否输出多个未知类） |
| Liu, Deng, Chen, Shi, UniDA in rotating machinery FD: a self-supervised orthogonal clustering approach | 期刊 RESS（据认知 1 区） | 2025 | 10.1016/j.ress.2025.110828 | yes | 仅核实题录（无摘要）：自监督正交聚类做 UniDA | 需人工读全文 |
| Li, Li, Xing, Cui, Iris time-frequency map visual feature-based cluster matching: a UniDA method for propulsion shafting FD | 期刊 Ocean Engineering（分区待查） | 2026 | 10.1016/j.oceaneng.2026.124450 | yes | 仅核实题录：时频图视觉特征 + 簇匹配 UniDA | 需人工读全文；题名显示同属“簇匹配”路线 |
| Liu, Zhang, Shao, Zhao, UniDA FD based on feature invariance and collaborative mutual learning | 期刊 MSSP（据认知 1 区） | 2026 | 10.1016/j.ymssp.2026.114723 | yes | 仅核实题录（MLNet 式互学习迁移到故障诊断的可能性大） | 需人工读全文 |
| Yu, Zhao, Zhang et al., A universal transfer network for machinery FD | 期刊 Computers in Industry（分区待查） | 2023 | 10.1016/j.compind.2023.103976 | yes | 自监督挖掘目标簇结构 + 熵对齐；开集分类器给出样本级不确定性判未知 | 样本级；单一 unknown |
| Fang, Liu, Wang, Deng, The Method Based on Clustering for Unknown Failure Diagnosis of Rolling Bearings (TCCP) | 期刊 IEEE TIM（据认知 2 区） | 2023 | 10.1109/TIM.2023.3251406 | yes | 迁移学习 + DTC 深度迁移聚类，按特征空间分布与已知样本比较诊断未知故障 | 借用 DTC；非跨转速 OSDA；未见源导出合并阈值 |
| Wang, Shi, Sun, Li, FCS-OSDA | 期刊 IEEE Sensors J.（分区待查） | 2024 | 10.1109/JSEN.2024.3381929 | yes | 熵最小化+多样性最大化+动量记忆聚类，联合熵伪决策边界分离未知 | 单一 unknown；样本级 |
| Zhang W. et al., OSDA in machinery fault diagnostics using instance-level weighted adversarial learning | 期刊 IEEE TII（据认知 1 区） | 2021 | 10.1109/TII.2021.3054651 | yes | 实例级加权对抗，识别未知故障 | 单一 unknown |
| Zhang W. et al., UniDA in fault diagnostics with hybrid weighted deep adversarial learning | 期刊 IEEE TII | 2021 | 10.1109/TII.2021.3064377 | yes | 加离群识别器的混合加权对抗 UniDA | 单一 unknown |
| Zhao C., Shen W., Adaptive open set domain generalization network (AOSDGN) | 期刊 RESS | 2022 | 10.1016/j.ress.2022.108672 | yes | 开集域泛化，局部类簇 + 自适应阈值 | 域泛化；单一 unknown |
| Generalized OSDA in mechanical FD using multiple metric weighting learning network | 期刊 AEI（据认知 1 区） | 2023 | 10.1016/j.aei.2023.102033 | yes | 多度量加权的广义 OSDA | 单一 unknown（据题名/检索摘要） |
| Wang et al., Self-Supervised-Enabled Open-Set Cross-Domain FD (SEOC) | 期刊 IEEE TII | 2024 | 10.1109/TII.2024.3396335 | yes | 自监督 + “挤压置信规则”判未知 | 样本级置信规则 |
| Multiweight Adversarial OSDA Network with Unknown Faults | 期刊 IEEE Sensors J. | 2023 | 10.1109/JSEN.2023.3329468 | yes | 多权重对抗 OSDA | 单一 unknown |
| Shao et al., UniDA in IFD via Simulating Unseen Classes (SUC) | 期刊 IEEE TASE（分区待查） | 2025 | 10.1109/TASE.2024.3502426 | yes | 在数据/特征层合成“新类”模拟未知故障 | 不做未知类发现 |
| Unknown-class recognition adversarial network for OSDA FD | 期刊 J. Intell. Manuf.（分区待查） | 2024 | 10.1007/s10845-024-02395-2 | yes | 未知类识别对抗网络 | 单一 unknown |
| Sun, Xia, Zhou, Self-supervised cross-domain open-set FD based on graph learning under time-varying speed | 期刊 J. Intell. Manuf. | 2025 | 10.1007/s10845-025-02711-4 | yes | 变转速下图学习 + 自适应开集阈值（据 TLDR） | 与“跨转速”场景相同；但阈值样本级、单一 unknown（需读全文核实） |
| Cross-domain open-set FD based on adversarial network with multiple auxiliary classifiers | 期刊 IEEE TII | 2022 | 10.1109/TII.2021.3138558 | yes | 多辅助分类器对抗 | 单一 unknown |
| Target domain slanted adversarial network (TDSAN) | 期刊 IEEE TIM | 2023 | 10.1109/TIM.2023.3271736 | yes | 目标域倾斜对抗 OSFD | 单一 unknown |
| Multi-source weighted deep transfer network for open-set FD | 期刊 IEEE TCYB（据认知 1 区） | 2023 | 10.1109/TCYB.2022.3195355 | yes | 多源加权开集迁移 | 单一 unknown |
| Multi-adversarial deep transfer network for multi-source open-set FD | 期刊 KBS（据认知 1 区） | 2023 | 10.1016/j.knosys.2023.111106 | yes | 多源开集对抗 | 单一 unknown |
| Open set multi-source DA with complementary transferability metric | 期刊 Neural Networks（分区待查） | 2023 | 10.1016/j.neunet.2023.02.025 | yes | 互补可迁移性度量 | 单一 unknown |
| Combining theoretical bound and deep adversarial network for open-set diagnosis transfer | 期刊 Neurocomputing（据认知 2 区） | 2023 | 10.1016/j.neucom.2023.126391 | yes | 开集界 + 对抗 | 单一 unknown |
| Mei et al., Cross-domain open-set FD using prototype learning and EVT | 期刊 Applied Acoustics（分区待查） | 2024 | 10.1016/j.apacoust.2023.109749 | yes | 原型学习 + EVT 拒识 | 源校准 EVT；单一 unknown |
| Cross-domain emerging fault diagnosis using source-free self-supervised DA network | 期刊 机械工程学报 JME（中文 EI，分区不适用/待查） | 2025 | 10.3901/JME.2025.03.067 | yes | 无源；信息熵伪标签 + 对抗训练检测新出现故障（汽车齿轮箱） | 新故障作为整体检测，未区分多类 |
| Universal source-free DA with feature decomposition for machinery FD | 期刊 ESWA（据认知 1 区） | 2026 | 10.1016/j.eswa.2025.129986 | yes | 仅核实题录（LEAD 式特征分解迁移到故障诊断） | 需读全文 |
| A UniDA method based on self-supervised clustering for machinery FD (SSCN) | 会议 M2VIP | 2024 | 10.1109/M2VIP62491.2024.10746101 | yes | 自监督聚类网络做 UniDA | 会议；样本相似度聚类 |
| An intelligent approach to detecting novel fault classes for centrifugal pumps (CNN + unsupervised) | 会议 ICSPIS | 2021 | 10.1109/ICSPIS54653.2021.9729350 | yes | 离心泵：CNN 特征 + t-SNE + 聚类检测新故障，再扩充网络 | **同为离心泵新故障**，但无跨域，无类数自动估计 |

检索结论（B）：2021–2026 故障诊断 OSDA 期刊论文绝大多数把未知类视为单一“unknown”；明确做“多个未知故障类发现且自动定数”的跨工况工作，本次**未检索到**（RESS 2025、Ocean Eng 2026 两篇须人工核实）。

### C. 能量距离 / MMD 等分布级距离用于簇-类匹配或未知检测

| 论文 | 类型/期刊 | 年 | DOI | Crossref | 做了什么 | 与本方法关系 |
|---|---|---|---|---|---|---|
| Székely & Rizzo, Energy statistics: a class of statistics based on distances | 期刊 J. Stat. Plan. Inference（分区待查） | 2013 | 10.1016/j.jspi.2013.03.018 | yes | 能量距离理论综述 | 能量距离定义的引用来源 |
| Székely & Rizzo, Hierarchical clustering via joint between-within distances (energy / e-clustering) | 期刊 J. Classification（分区待查） | 2005 | 10.1007/s00357-005-0012-9 | yes | 以能量距离为簇间距离的层次聚类，推广 Ward 法 | **步骤 5 的最直接前身**：用能量距离做层次合并；差异在于本方法的停止阈值 ρ_s 来自源域 |
| França, Rizzo, Vogelstein, Kernel k-Groups via Hartigan's Method | 期刊 IEEE TPAMI | 2021 | 10.1109/TPAMI.2020.2998120 | yes | 基于能量统计的 k-groups 聚类 | 能量距离聚类，可作对比/引用 |
| Sejdinovic et al., Equivalence of distance-based and RKHS-based statistics | 期刊 Annals of Statistics（据认知 1 区） | 2013 | 10.1214/13-AOS1140 | yes | 证明能量距离是特定（距离诱导）核下的 MMD | **审稿人可能据此质疑“能量距离 vs MMD”新颖性**，需正面引用 |
| Kang et al., CAN / CDD (TPAMI 版) | 期刊 IEEE TPAMI | 2022 | 10.1109/TPAMI.2020.3029948 | yes | 类条件 MMD：类内最小化、类间最大化，交替聚类估计伪标签 | 闭集；见 G |
| Zhu et al., DSAN (LMMD) | 期刊 IEEE TNNLS（据认知 1 区） | 2021 | 10.1109/TNNLS.2020.2988928 | yes | 局部（子域）MMD 对齐 | 闭集，样本软权重 |
| Lin et al. (IoT-J 2025) | 见 B | | | | 共有类用 CDD | 故障诊断中已有“簇匹配 + 类条件 MMD” |

检索结论（C）：未检索到把能量距离用作**目标簇 vs 源类**的分布级距离、并据此做已知/未知判定的 DA 工作；能量距离在 DA 中多以“能量模型 (energy-based model)”出现，与 Székely 能量统计无关（检索中已排除，如 EADA、energy-constrained self-training）。

### D. Otsu / 自适应阈值用于未知拒识

| 论文 | 类型/期刊 | 年 | DOI / URL | Crossref | 做了什么 | 差异 |
|---|---|---|---|---|---|---|
| Otsu, A threshold selection method from gray-level histograms | 期刊 IEEE TSMC | 1979 | 10.1109/TSMC.1979.4310076 | yes | 类间方差最大化阈值 | 方法来源 |
| Mussard, Pacheco, Berar, Gasso, UniJDOT: Deep Joint Distribution OT for UniDA on Time Series | 会议 IJCNN | 2025 | 10.1109/IJCNN64981.2025.11229152 | yes | 对每个目标 batch 的样本最大概率做二值自动阈值（比较了 Yen、Otsu、Triangle、Li，Yen 最好、Otsu 次之）区分共有/未知 | **最接近的“目标自适应 Otsu”先例**；差异：样本级置信度、batch 级；本方法在**目标簇级**对 log 能量距离做 Otsu |
| Velasco-Gallego & Lazakis, RADIS | 期刊 ESWA | 2022 | 10.1016/j.eswa.2022.117634 | yes | LSTM-VAE + 多级 Otsu 阈值做船舶机械异常检测 | 单域异常检测，无 DA、无类发现 |
| OVANet | 见 A | | | | 源数据学习阈值 | 源校准 |
| Imbalanced OSDA moving-threshold (TMM 2024) | 见 A | | | | 移动阈值 | 样本级 |
| Open set DA via unknown construction and dynamic threshold estimation | 期刊 Neurocomputing | 2025 | 10.1016/j.neucom.2025.130668 | yes | 仅核实题录：构造未知 + 动态阈值估计 | 需读全文 |
| An open-set method for unknown bogie bearing faults (hybrid open score relation network) | 期刊 IEEE TIM | 2024 | 10.1109/TIM.2024.3480217 | yes | 用训练集开放分数建立自适应阈值 | 源/训练集校准、样本级、非 DA |
| Deep-learning-based open set FD by EVT | 期刊 IEEE TII | 2022 | 10.1109/TII.2021.3070324 | yes | EVT 拒识 | 源校准 |
| HyMOS (Bucci et al.) | 会议 WACV | 2022 | 10.1109/WACV51458.2022.00110 | yes | 基于数据分布的自步阈值 | 样本级 |
| FIDAL（联邦主动学习，Otsu 做 OOD 拒识） | 预印本 arXiv 2609.31637 | – | https://arxiv.org/abs/2609.31637 | 不适用 | 每客户端每轮对覆盖信号做 Otsu | 预印本，不计 |

检索结论（D）：Otsu 已被用于 UniDA（样本级，UniJDOT）与异常检测；**未检索到在“簇级分布距离”上做 Otsu 判定已知/未知簇的工作**。论文中应把 UniJDOT 作为“自动阈值”先例引用，并说明簇级 vs 样本级的差别。

### E. 见第 3 节（K 选择综述）。

### F. 伪标签（自训练）监督对比学习

| 论文 | 类型/期刊 | 年 | DOI / URL | Crossref | 做了什么 | 差异 |
|---|---|---|---|---|---|---|
| Khosla et al., Supervised Contrastive Learning | 会议 NeurIPS | 2020 | https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html | 会议，无 DOI | SupCon 损失 | 损失来源 |
| Caron et al., DeepCluster | 会议 ECCV (LNCS) | 2018 | 10.1007/978-3-030-01264-9_9 | yes | k-means 伪标签与网络训练交替迭代 | “聚类 teacher + 迭代”的经典先例 |
| Ge et al., SpCL (Self-paced contrastive learning with hybrid memory) | 会议 NeurIPS | 2020 | https://proceedings.neurips.cc/paper/2020/hash/821fa74b50ba3f7cba1e6c53e8fa6845-Abstract.html | 会议，无 DOI | 域适应 re-ID：簇伪标签 + 对比学习，自步纳入可靠簇 | 簇级伪标签+对比 已有；无开集判定 |
| Pang et al., Time-frequency supervised contrastive learning via pseudo-labeling (变转速轴承 UDA) | 期刊 AEI | 2024 | 10.1016/j.aei.2023.102304 | yes | 变转速下伪标签监督对比 UDA（闭集） | 故障领域最接近；闭集、样本伪标签 |
| SupCon-based DA network for unsupervised FD of rolling bearing | 期刊 IEEE/ASME TMECH（据认知 1 区） | 2022 | 10.1109/TMECH.2022.3179289 | yes | SupCon + 互信息提升目标预测标签可靠性 | 闭集 |
| Domain invariant feature learning based on cluster contrastive learning (limited labels) | 期刊 IEEE SPL（分区待查） | 2023 | 10.1109/LSP.2023.3336564 | yes | 伪标签引导的对比预训练 | 闭集 |
| Semi-supervised contrastive DA network for FD under cross-working conditions | 期刊 IEEE IoT-J | 2025 | 10.1109/JIOT.2025.3547406 | yes | 动态限制低质伪标签的对比与 DA 损失 | 闭集 |
| Calibrated Adaptive Teacher for domain-adaptive IFD | 期刊 Sensors（分区待查） | 2024 | 10.3390/s24237539 | yes | 校准置信度的自训练 teacher | 闭集、样本置信度 |
| HyMOS | 会议 WACV | 2022 | 10.1109/WACV51458.2022.00110 | yes | 多源 OSDA 中用 SupCon + 自训练 | 单一 unknown |
| GLC++ | 见 A | | | | 对比亲和学习 | 无源 |

检索结论（F）：“聚类伪标签 → 监督对比 → 迭代”已是成熟范式，本方法的差异只在 teacher（能量距离簇级判定，含多个未知类）与“学习特征 + 手工特征拼接”。建议作为**方法组件**而非独立创新点表述。

### G. 簇级分布对齐 + 未知分离（检验计划扩展）

| 论文 | 类型/期刊 | 年 | DOI / URL | Crossref | 做了什么 | 与计划扩展差异 |
|---|---|---|---|---|---|---|
| Kang et al., CAN/CDD（TPAMI 版；CVPR 2019 原版见 https://openaccess.thecvf.com/content_CVPR_2019/html/Kang_Contrastive_Adaptation_Network_for_Unsupervised_Domain_Adaptation_CVPR_2019_paper.html） | 期刊 IEEE TPAMI | 2022 | 10.1109/TPAMI.2020.3029948 | yes | 类条件 MMD，类内拉近、类间推远，聚类估计目标标签 | **结构上与计划损失几乎一致**（拉近匹配、推远不同类），但闭集，无未知簇 |
| DCC | 见 A | 2021 | | | 共有簇用 CDD 对齐；私有簇原型正则 | 已在 UniDA 中“匹配簇对齐 + 私有簇单独处理”；未见私有簇间分布级互斥 |
| Lin et al., IoT-J 2025 | 见 B | 2025 | | | 故障诊断中簇匹配 + CDD 对齐共有类 | 同上 |
| Kundu et al., Subsidiary Prototype Alignment (SPA) | 会议 NeurIPS | 2022 | 10.52202/068431-2150 | yes | 用辅助原型对齐缓解已知/未知误对齐 | 原型级、单一 unknown |
| Liu et al., Separate to Adapt (STA) | 会议 CVPR | 2019 | 10.1109/CVPR.2019.00304 | yes | 由粗到细加权分离未知并加权对齐 | 样本加权、单一 unknown |
| Saito et al., OSBP | 会议 ECCV (LNCS) | 2018 | 10.1007/978-3-030-01228-1_10 | yes | 对抗式将目标推离或对齐边界 | 样本级、单一 unknown |
| DSAN (LMMD) | 见 C | | | | 子域 MMD | 闭集 |
| Sejdinovic 2013 | 见 C | | | | 能量距离 = 距离核 MMD | 削弱“能量距离替代 MMD”的新颖性 |

检索结论（G）：拉近“匹配簇-源类”、推远“不同类”的簇级分布损失已有（CDD、DCC、Lin 2025）。**未检索到同时包含“未知簇 vs 全部已知类推远”与“未知簇彼此推远（分布级）”并用源导出间隔 ρ_s 的损失。** 建议主张点放在后两项。

---

## 3. K（未知类数）选择方法综述（Topic E）

本方法设定：仅 2 个已知类（源域有标注），目标域无标注且存在域偏移；流程为 K=10 过聚类 → 簇级判定 → 未知簇合并定数。

| 方法 | 出处（已核实） | 需要什么 | 能否用于本设定 | 备注 |
|---|---|---|---|---|
| GCD k 估计：在全体数据上对不同 k 跑 k-means，以**标注子集聚类准确率**为目标，用 Brent 法搜索 | Vaze et al., CVPR 2022，10.1109/CVPR52688.2022.00734 | 标注与无标注同域；足够多已知类使准确率曲线有信息量 | **较差**：只有 2 个已知类，准确率对 k 几乎不敏感；且源/目标跨域 | 可作为对比基线说明其失效原因 |
| DTC 探针类法：从已知类中划出 probe 类混入无标注集，用其聚类质量选 k | Han et al., ICCV 2019，10.1109/ICCV.2019.00849 | 需要把一部分已知类当“伪新类”，同时保留其余已知类 | **不可用**：2 个已知类无法再分出探针集与训练集 | – |
| AutoNovel（DTC 估计扩展） | Han et al., IEEE TPAMI 2022，10.1109/TPAMI.2021.3091944 | 同上 | 不可用 | – |
| GPC：半监督 GMM，EM 中分裂/合并估计类数 | Zhao et al., ICCV 2023，10.1109/ICCV51070.2023.01524 | 表示学习 + 标注数据 | 部分可用（需深度训练，标注少时不稳） | 分裂/合并思想与本方法相通 |
| 表格 NCD：隐藏部分已知类做 k 折交叉验证调参并估计新类数 | Troisemaine et al., DMKD 2024，10.1007/s10618-024-01025-y | 多个已知类 | 不可用（2 类） | – |
| Gap statistic | Tibshirani, Walther, Hastie, JRSS-B 2001，10.1111/1467-9868.00293 | 仅无标注数据 + 参考零分布 | **可用**（只作用于未知簇样本池） | 对非球形/各向异性簇偏差较大 |
| Prediction strength | Tibshirani & Walther, JCGS 2005，10.1198/106186005X59243 | 仅无标注；两半交叉预测 | **可用** | 倾向于选小 k，适合“保守定数” |
| 聚类稳定性（子采样） | Ben-Hur et al., PSB 2002，10.1142/9789812799623_0002；Lange et al., Neural Computation 2004，10.1162/089976604773717621 | 仅无标注；重复子采样 | **可用** | 已知偏向 k=2；样本少时方差大 |
| X-means（BIC） | Pelleg & Moore, ICML 2000（无 DOI，会议） | 仅无标注；高斯假设 | 可用 | BIC 在高维、样本少时易过分裂 |
| G-means（逐簇 2-means 分裂 + Anderson–Darling 正态检验） | Hamerly & Elkan, NIPS 2003，https://proceedings.neurips.cc/paper_files/paper/2003/hash/234833147b97bb6aed53a8f4f1c7a7d8-Abstract.html | 仅无标注；显著性水平 α | **可用，且与 ρ_s 思路最接近**（都基于“2-means 分裂是否显著”） | 本方法相当于把“是否该分裂”的判据换成**由源已知类标定的能量距离尺度** |
| Eigengap | von Luxburg, Stat. Comput. 2007，10.1007/s11222-007-9033-z | 相似度图与尺度参数 | 可用 | 对核宽敏感 |
| Silhouette | Rousseeuw, J. Comput. Appl. Math. 1987，10.1016/0377-0427(87)90125-7 | 仅无标注 | 可用 | 常用诊断指标 |
| 能量层次聚类（e-clustering）按合并高度截断 | Székely & Rizzo, J. Classif. 2005，10.1007/s00357-005-0012-9 | 仅无标注；截断高度 | 可用 | **与步骤 5 同构**，差别只在截断阈值来源 |
| DCC 域一致性分数搜索 K | CVPR 2021，见 A | 源/目标簇的跨域一致性 | 可用但需深度训练、计算量大 | 主要竞争方法 |
| 故障诊断中自动估计未知故障数 | 本次**未检索到**明确的期刊工作 | – | – | TCCP（TIM 2023）借用 DTC，但未见独立的类数估计验证 |

推荐 2–3 个作为对照/替代：
1. **G-means 式分裂检验**：与 ρ_s 的“2-means 自分裂”逻辑最接近，可直接说明本方法是“用源已知类标定分裂/合并尺度”，并作为消融对照（α 替代 ρ_s）。只需无标注数据。
2. **Prediction strength 或 Gap statistic**：作用在“判为未知”的样本池上，纯无监督、无需已知类，是最常见的类数估计基线，便于回答审稿人“为何不用标准方法”。
3. **聚类稳定性（Lange 2004）**：作为鲁棒性检查（对 ρ_s 得出的未知类数做子采样稳定性验证），不依赖已知类数量。
不推荐 GCD/DTC/AutoNovel 作为主基线（2 个已知类 + 跨域使其失效），但应在文中说明不可用的理由。

---

## 4. 可直接引用的期刊文献清单（DOI 均经 Crossref 核验）

优先 2021–2026：
1. Lin F, Guo C, Zhao Z, Zhang X, et al. A Universal Domain Adaptation Method With Cluster Matching for Machinery Fault Diagnosis. IEEE Internet of Things Journal, 2025, 12: 7487–7502. 10.1109/JIOT.2024.3496928
2. Liu, Deng, Chen, Shi, et al. Universal domain adaptation in rotating machinery fault diagnosis: A self-supervised orthogonal clustering approach. Reliability Engineering & System Safety, 2025, 257: 110828. 10.1016/j.ress.2025.110828（需读全文）
3. Li C, Li G, Xing P, Cui, et al. Iris time-frequency map visual feature-based cluster matching: A universal domain adaptation method for propulsion shafting fault diagnosis. Ocean Engineering, 2026, 351: 124450. 10.1016/j.oceaneng.2026.124450（需读全文）
4. Liu, Zhang, Shao, Zhao, et al. A universal domain adaptation fault diagnosis method based on feature invariance and collaborative mutual learning. MSSP, 2026, 258: 114723. 10.1016/j.ymssp.2026.114723
5. Yu, Zhao, Zhang, Tian, et al. A universal transfer network for machinery fault diagnosis. Computers in Industry, 2023, 151: 103976. 10.1016/j.compind.2023.103976
6. Fang, Liu, Wang, Deng, et al. The Method Based on Clustering for Unknown Failure Diagnosis of Rolling Bearings. IEEE TIM, 2023, 72. 10.1109/TIM.2023.3251406
7. Wang, Shi, Sun, Li, et al. Open-Set Domain Adaptation via Feature Clustering and Separation for Fault Diagnosis. IEEE Sensors J., 2024, 24: 16347–16361. 10.1109/JSEN.2024.3381929
8. Zhang W, et al. Open-Set Domain Adaptation in Machinery Fault Diagnostics Using Instance-Level Weighted Adversarial Learning. IEEE TII, 2021. 10.1109/TII.2021.3054651
9. Zhang W, et al. Universal Domain Adaptation in Fault Diagnostics With Hybrid Weighted Deep Adversarial Learning. IEEE TII, 2021. 10.1109/TII.2021.3064377
10. Zhao C, Shen W. Adaptive open set domain generalization network. RESS, 2022. 10.1016/j.ress.2022.108672
11. Wang, Gao, Li, Gao, et al. Self-Supervised-Enabled Open-Set Cross-Domain Fault Diagnosis Method for Rotating Machinery. IEEE TII, 2024, 20: 10314–10324. 10.1109/TII.2024.3396335
12. Sun, Xia, Zhou, et al. Self-supervised cross-domain open-set fault diagnosis method based on graph learning under time-varying speed conditions. J. Intell. Manuf., 2025, 37: 3861–3886. 10.1007/s10845-025-02711-4
13. Shao, Jing, Xia, Tang, et al. Universal Domain Adaptation in Intelligent Fault Diagnosis via Simulating Unseen Classes. IEEE TASE, 2025, 22: 9178–9189. 10.1109/TASE.2024.3502426
14. Generalized open-set domain adaptation in mechanical fault diagnosis using multiple metric weighting learning network. AEI, 2023. 10.1016/j.aei.2023.102033
15. Multi-adversarial deep transfer network for multi-source open-set fault diagnosis of rotating machinery with category shift. KBS, 2023. 10.1016/j.knosys.2023.111106
16. A Multi-Source Weighted Deep Transfer Network for Open-Set Fault Diagnosis of Rotary Machinery. IEEE TCYB, 2023. 10.1109/TCYB.2022.3195355
17. Mei, Zhu, Liu, Lin, et al. Cross-domain open-set fault diagnosis using prototype learning and extreme value theory. Applied Acoustics, 2024, 216: 109749. 10.1016/j.apacoust.2023.109749
18. Universal source-free domain adaptation method with feature decomposition for machinery fault diagnosis. ESWA, 2026, 299: 129986. 10.1016/j.eswa.2025.129986
19. Pang, Liu, Sun, Xu, et al. Time-frequency supervised contrastive learning via pseudo-labeling (time-varying speeds). AEI, 2024, 59: 102304. 10.1016/j.aei.2023.102304
20. Supervised Contrastive Learning-Based Domain Adaptation Network for Intelligent Unsupervised Fault Diagnosis of Rolling Bearing. IEEE/ASME TMECH, 2022. 10.1109/TMECH.2022.3179289
21. Semi-Supervised Contrastive Domain Adaptation Network for Fault Diagnosis of Rotating Machinery Under Cross-Working Conditions. IEEE IoT-J, 2025. 10.1109/JIOT.2025.3547406
22. Kang G, et al. Contrastive Adaptation Network for Single- and Multi-Source Domain Adaptation. IEEE TPAMI, 2022. 10.1109/TPAMI.2020.3029948
23. Zhu Y, et al. Deep Subdomain Adaptation Network for Image Classification. IEEE TNNLS, 2021. 10.1109/TNNLS.2020.2988928
24. Qu S, et al. GLC++. IEEE TPAMI, 2025. 10.1109/TPAMI.2025.3593669
25. Imbalanced OSDA via Moving-Threshold Estimation and Gradual Alignment. IEEE TMM, 2024. 10.1109/TMM.2023.3297768
26. Han K, et al. AutoNovel. IEEE TPAMI, 2022. 10.1109/TPAMI.2021.3091944
27. França G, Rizzo ML, Vogelstein JT. Kernel k-Groups via Hartigan's Method. IEEE TPAMI, 2021. 10.1109/TPAMI.2020.2998120
28. Velasco-Gallego C, Lazakis I. RADIS. ESWA, 2022. 10.1016/j.eswa.2022.117634
29. Open set domain adaptation via unknown construction and dynamic threshold estimation. Neurocomputing, 2025, 648: 130668. 10.1016/j.neucom.2025.130668
30. Zhao, Gao, Shen, Liu, et al. PGDA-Net: Physics-Guided Domain Adaptation for Cross-Condition Bearing Fault Diagnosis via Order-Domain Envelope Descriptors. Applied Sciences, 2026, 16: 10802. 10.3390/app162110802（物理特征相近工作，MDPI，分区较低）
31. Operating Condition Generalization Network for Fault Diagnosis of Brushless DC Motors. IEEE TIE, 2024. 10.1109/TIE.2024.3383037（阶次特征跨工况）
32. Subdomain Adaptation Order Network for Fault Diagnosis of Brushless DC Motors. IEEE TIM, 2024. 10.1109/TIM.2024.3350136
33. Physics-Informed Cross-Domain Fault Diagnosis for Rolling Bearings ... a Novel Feature Adaptation Framework. Eksploatacja i Niezawodność, 2026. 10.17531/ein/226160
34. Troisemaine C, et al. A practical approach to novel class discovery in tabular data. Data Min. Knowl. Discov., 2024. 10.1007/s10618-024-01025-y
35. 机械工程学报：Cross-domain Emerging Fault Diagnosis of Rotating Machinery Using Source-free Self-supervised Domain Adaptation Network, 2025, 61: 67. 10.3901/JME.2025.03.067

经典方法类期刊（理论依据，可引）：
- Székely & Rizzo, JSPI 2013, 10.1016/j.jspi.2013.03.018；Székely & Rizzo, J. Classification 2005, 10.1007/s00357-005-0012-9；Sejdinovic et al., Ann. Stat. 2013, 10.1214/13-AOS1140
- Otsu, IEEE TSMC 1979, 10.1109/TSMC.1979.4310076
- Tibshirani et al., JRSS-B 2001, 10.1111/1467-9868.00293；Tibshirani & Walther, JCGS 2005, 10.1198/106186005X59243；Lange et al., Neural Comput. 2004, 10.1162/089976604773717621；von Luxburg, Stat. Comput. 2007, 10.1007/s11222-007-9033-z；Rousseeuw, JCAM 1987, 10.1016/0377-0427(87)90125-7
- Fyfe & Munck, MSSP 1997, 10.1006/mssp.1996.0056（计算阶次跟踪）；Randall & Antoni, MSSP 2011, 10.1016/j.ymssp.2010.07.017（包络分析）
- Li Y, et al. Adaptive Batch Normalization for practical domain adaptation. Pattern Recognition, 2018. 10.1016/j.patcog.2018.03.005（按域标准化的依据）

会议（可引，但不属于期刊清单）：DCC（10.1109/CVPR46437.2021.00963）、UniOT（10.52202/068431-2140）、CROW（PMLR v235 wen24b）、GCD（10.1109/CVPR52688.2022.00734）、DTC（10.1109/ICCV.2019.00849）、OVANet、GLC、LEAD、SE-CC、UniJDOT（10.1109/IJCNN64981.2025.11229152）、DeepCluster、SupCon、SpCL、G-means、X-means。

---

## 5. 检索记录

### 5.1 网页检索（64 条）
1. Domain Consensus Clustering for Universal Domain Adaptation Li CVPR 2021
2. Unified Optimal Transport Framework for Universal Domain Adaptation UniOT NeurIPS 2022
3. Upcycling Models under Domain and Category Shift GLC Qu CVPR 2023
4. LEAD Learning Decomposition of Source-free Universal Domain Adaptation CVPR 2024
5. open-set domain adaptation fault diagnosis multiple unknown classes clustering discovery
6. novel fault discovery domain adaptation unknown fault classes clustering mechanical
7. generalized category discovery fault diagnosis
8. open-set fault diagnosis unknown fault clustering number of unknown faults estimation
9. energy distance domain adaptation Székely energy statistic deep transfer
10. Otsu threshold open-set domain adaptation unknown rejection
11. Otsu adaptive threshold unknown fault detection open-set transfer fault diagnosis
12. universal domain adaptation Otsu threshold separate common and private samples
13. Generalized Category Discovery Vaze CVPR 2022 estimating number of categories Brent
14. Learning to Discover Novel Visual Categories via Deep Transfer Clustering ICCV 2019 estimating number of classes
15. Contrastive Adaptation Network for Unsupervised Domain Adaptation Kang CVPR 2019 contrastive domain discrepancy
16. open-world fault diagnosis new fault classes clustering transfer learning unknown number of faults
17. centrifugal pump fault diagnosis open-set domain adaptation variable speed
18. universal domain adaptation fault diagnosis clustering private classes Mechanical Systems and Signal Processing
19. "novel fault" discovery cross-domain "category discovery" rotating machinery 2024（0 结果）
20. open-set domain adaptation fault diagnosis unknown classes multiple categories discover IEEE Transactions Industrial Informatics
21. Lin Guo Zhao Chen universal domain adaptation cluster matching machinery fault diagnosis journal
22. "A universal transfer network for machinery fault diagnosis" Computers in Industry
23. open set domain adaptation fault diagnosis discovering unknown faults subclasses clustering target private multiple unknown fault types identify
24. "open-set" fault diagnosis "unknown faults" clustering "Reliability Engineering & System Safety" 2023 2024 novel classes discovery
25. class-conditional MMD cluster matching open-set domain adaptation unknown detection distribution distance
26. energy distance fault diagnosis transfer learning domain discrepancy bearing
27. Székely Rizzo hierarchical clustering via joint between-within distances energy Journal of Classification
28. "Otsu" "open set" domain adaptation automatic threshold entropy bimodal known unknown
29. open-set semi-supervised or domain adaptation adaptive threshold Otsu method unknown samples fault diagnosis bearing gearbox
30. MLNet mutual learning open-set domain adaptation universal IEEE TCSVT
31. UniAM universal domain adaptation attention matching ICCV 2023
32. unknown-aware graph regularization robust semi-supervised learning uncurated data / open-set domain adaptation
33. Ben-Hur Elisseeff Guyon stability based method discovering structure clustered data 2002
34. Lange Roth Braun Buhmann stability-based validation of clustering solutions Neural Computation 2004
35. Tibshirani Walther Hastie estimating number of clusters gap statistic JRSS B 2001
36. X-means Pelleg Moore extending k-means efficient estimation number of clusters ICML 2000
37. pseudo-label supervised contrastive learning domain adaptation fault diagnosis clustering teacher
38. estimating number of unknown classes novel class discovery without known k 2023 2024 CVPR ICCV
39. Hamerly Elkan learning the k in k-means G-means NIPS 2003
40. eigengap heuristic number of clusters von Luxburg tutorial spectral clustering Statistics and Computing
41. Unsupervised Open Domain Recognition / OSDA clustering target private multiple unknown classes "number of unknown classes"
42. prototype alignment open set domain adaptation push unknown away from known classes loss
43. cluster-level alignment open-set domain adaptation class-conditional MMD target clusters unknown separation fault diagnosis
44. order tracking features variable speed fault diagnosis transfer learning physics-informed features domain invariance
45. Self-Paced Learning for Open-Set Domain Adaptation / Separate to Adapt progressive separation
46. Universal Domain Adaptation through Self-Supervision DANCE neighborhood clustering entropy separation NeurIPS 2020
47. Adapt via Bayesian Nonparametric Clustering fine-grained classification model recycling domain and category shift TMLR
48. Otsu pseudo-label selection domain adaptation fault diagnosis adaptive threshold
49. open set fault diagnosis new fault types clustered into multiple categories DBSCAN domain adaptation Measurement 2023
50. "open-world" domain adaptation fault diagnosis "novel categories" discover cluster ESWA OR "Knowledge-Based Systems"
51. CROW Cross-domain Open-world Discovery Wen Brbić ICML 2024 proceedings
52. Exploring Category-Agnostic Clusters for Open-Set Domain Adaptation Pan CVPR 2020
53. "cluster matching" universal domain adaptation fault diagnosis density clustering Fanwei Lin Zhibin Zhao 2025
54. Wasserstein distance cluster-to-class matching unknown class detection domain adaptation target clusters
55. Supervised contrastive learning Khosla NeurIPS 2020 / contrastive pseudo-label open set domain adaptation cluster
56. supervised contrastive domain adaptation fault diagnosis pseudo labels target domain journal 2023 Mechanical Systems and Signal Processing
57. "A universal domain adaptation method based on self-supervised clustering for machinery fault diagnosis"
58. "Otsu" novel fault detection unsupervised clustering vibration unknown fault threshold rotating machinery
59. estimate number of unknown fault classes open-set fault diagnosis clustering silhouette elbow novel faults
60. "Universal domain adaptation in rotating machinery fault diagnosis: A self-supervised orthogonal clustering approach"
61. "Iris time-frequency map" cluster matching universal domain adaptation propulsion shafting abstract
62. self-supervised orthogonal clustering universal domain adaptation rotating machinery Liu Deng Chen Shi RESS 2025
63. Li Congyue propulsion shafting universal domain adaptation cluster matching iris time-frequency unknown faults
64. feature invariance collaborative mutual learning universal domain adaptation fault diagnosis MSSP 2026

### 5.2 Crossref / 其他数据库
- Crossref `works?query.bibliographic=<题名>`：对 §2–§4 全部论文题名逐条检索（约 85 条），用于发现 DOI 与新近期刊（如 IoT-J 2025、RESS 2025、Ocean Eng 2026、MSSP 2026、ESWA 2026 等即由此发现）。
- Crossref `works/<DOI>`：对全部列出 DOI（约 85 个）逐一获取并核对题名、刊名/会议名、年份，全部一致。
- Semantic Scholar / OpenAlex：用于补充摘要；多数 Elsevier 论文无摘要，已在表中注明“仅核实题录”。
- 全文核对：DCC（CVF PDF）确认其以域一致性分数定 K、共有簇用 CDD；CROW（arXiv PDF）确认 K 作为先验给定、用共现矩阵+阈值 τ 多对一匹配；UniJDOT（arXiv HTML）确认在目标 batch 样本最大概率上做二值自动阈值并比较 Otsu/Yen 等。

### 5.3 局限
- 中国知网（CNKI）中文学位论文/期刊未检索（无访问）；建议用中文关键词“开集域适应 未知故障 聚类 类别数估计 / 能量距离 / Otsu”在 CNKI 补查。
- IEEE Xplore / ScienceDirect 全文不可访问；RESS 2025（10.1016/j.ress.2025.110828）、Ocean Eng 2026（10.1016/j.oceaneng.2026.124450）、MSSP 2026（10.1016/j.ymssp.2026.114723）、ESWA 2026、Neurocomputing 2025 的方法细节未读到，结论对它们是“待确认”。
- 分区信息为个人认知，须按最新分区表核对。
