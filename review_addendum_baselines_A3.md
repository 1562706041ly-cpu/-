# 审阅补充：基线复用、A3 边界与 A2 阈值冻结

本文件补充 register_v1_baseline_ablation.md，状态仍为冻结前审阅补充。正式批量运行前必须将本补充合并进登记正文，并通过代码审计。

## 1. MSP 与 Mahalanobis：优先复用既有 cmp-feat / cmp-otsu 实现

已检查仓库历史分支 result-cmp-feat 与 result-cmp-otsu：

- MSP：FeatEnc 为 d→256→128→64，层间 ReLU，接 Linear(64,2)；源域两个已知类平衡采样，每类每步16个样本；Adam，lr=1e-3，weight_decay=1e-4，2000 steps；torch seed 与 batch generator seed 按运行 seed 固定。未知分数为 1−max softmax。
- Mahalanobis：两个已知类分别估计均值；共享类内协方差由各类去均值残差拼接后用 sklearn.covariance.LedoitWolf 拟合；未知分数为到类均值的最小平方 Mahalanobis 距离。
- 既有 cmp-otsu 的目标 Otsu：对正值未知分数取 log，调用 v34.otsu_split；log(score)>threshold 判未知，阈值仅由 T_adapt 无标签分数拟合。
- cmp-otsu 中历史源域阈值仅属于各自基线：MSP 使用源域标注样本 MSP 的第5百分位（等价于 1−MSP 的第95百分位）；Mahalanobis 使用源域标注样本最小平方 Mahalanobis 距离的第95百分位。这些公式不能误写成 v1 A2 的 rho_s 阈值。

特别注意：cmp-feat 历史代码曾将统一预处理后的输入乘 sqrt(d) 供网络训练。当前登记要求所有方法输入逐数组一致，因此必须检查并处理这一缩放；未经登记不得默默保留或删除该缩放。若无法做到 MSP 与 v1 的实际输入逐数组一致，阻断 MSP 正式比较。

## 2. A3 样本级拒识的未知簇衔接与边界保护

- 令 T_adapt 样本级拒识数为 n_rej，实际初始过分割数 K0' = min(10,n_rej)。
- n_rej=0：不运行 K-means，记录 K_hat_u=0；T_eval 中被拒识的样本记为 unknown-unassigned；未知聚类条件准确率、NMI、ARI 记 NA。
- n_rej=1：仅形成一个初始簇，不调用要求至少两个簇的合并程序。
- n_rej≥2：在 T_adapt 拒识样本上按冻结 seed 运行 K-means，K0'=min(10,n_rej)，再按冻结 rho_s 合并。
- 合并后每个未知簇中心定义为该合并簇内全部 T_adapt 拒识样本的算术均值，位于统一预处理后的 L2 特征空间；不使用 T_eval 更新中心。
- T_eval 中被样本级 Otsu 拒识的样本，按同一 L2 空间中的最近冻结合并中心（欧氏距离，等价弦距离）分配，并继承该未知类编号。若没有冻结中心，则标记 unknown-unassigned。
- T_eval 未被拒识的样本保留样本级最近已知类预测。
- 上述所有预测与分配均不得读取 T_eval 标签。必须为 n_rej=0、1、2、9、10、>10 编写边界单元测试。

## 3. A2 源域阈值的精确公式：当前仍是阻断项

A2 仅替换 v1 的阈值来源。冻结前必须从既有 v1 原始登记、代码及离心泵消融材料恢复并明确：
- 阈值所作用的具体距离/分数；
- 源域样本或源域拆半簇的统计对象；
- 分位数、最大值或其他精确统计公式；
- log/非 log 空间、epsilon、比较方向；
- 阈值如何应用于 T_adapt 与 T_eval。

不得用 cmp-otsu 的 MSP 第5百分位或 Mahalanobis 第95百分位代替 v1 的 rho_s 阈值。未恢复原公式前，A2 不得运行。

## 4. 冻结前检查表

1. 统一预处理逐数组一致（特别检查 sqrt(d) 缩放）。
2. MSP 结构、训练步数、采样、seed、分数方向与 Otsu 实现均固定。
3. Mahalanobis 类均值、Ledoit-Wolf 协方差、分数方向与数值检查固定。
4. A3 最近冻结合并中心分配已实现并通过所有边界测试。
5. A2 v1 源域阈值原公式已从原始材料恢复并写回主登记。
6. 所有预测阶段不加载 ya/ye；只有最终评价阶段读取目标标签。
7. 离心泵冒烟只检查流程，不查看/报告性能、不调参。
