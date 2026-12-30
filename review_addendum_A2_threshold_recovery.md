# A2 阈值公式恢复与三设备兼容性决策

状态：审阅补充，尚未冻结。依据 v33-cs/v33.py、design-v3/addendum_v3_3.md、v34-cs/v34.py、design-v3/addendum_v3_4.md 的历史实现恢复。

## 1. 已恢复的 v3.3 原始已知/未知判定阈值

v33 的 tau_source(Ss,d)：
- 对每个已知类 c，在源域有标签窗口中按 installation 留一；
- P 为留出 installation 的该类有标签窗口；
- Q 为其余 installation 的该类有标签窗口；
- 计算弦距离能量距离 V-statistic E(P,Q)；
- tau_s = max_{c,installation} E(P,Q)；
- MO 判定阈值 tau = 1.5 * tau_s。

match_MO：每个目标簇 j 计算 e_j=min_c E(j,c)，e_j<=tau 判已知；否则未知；并执行“每个已知类至少认领一个簇”的 fallback。

## 2. v3.4 的 rho_s 是另一种统计量，不应冒称为 tau_s

v34 的 rho_source(Ss,d,seed)：
- 对每个已知类的源域有标签窗口 X，使用 KMeans(n_clusters=2,n_init=10,random_state=seed) 拆分；
- 计算两个子集之间的弦距离能量距离；
- rho_s = 所有已知类拆半能量距离的最大值。

历史 v3.4 将 rho_s 用作**未知簇之间层次合并的截断阈值**，并没有在历史代码中定义 tau=1.5*rho_s 作为已知/未知拒识阈值。

因此，tau_s (LOIO installation spread) 与 rho_s (KMeans-2 split spread) 统计定义不同；不能仅因两者都表示类内分布跨度就声称数学等价。

## 3. 三设备正式审计的 A2 预注册决策

由于 HUST 每类没有至少两个独立源域 installation，原始 LOIO tau_s 在 HUST 不可估计。为避免三个设备使用不同阈值估计器，A2 主比较统一采用 v3.4 已有、跨设备可计算的 rho_s 估计器，定义：

- rho_s 按 v34 原始实现计算：每个已知类 KMeans(2,n_init=10,random_state=seed)，两半 V-statistic 弦能量距离，取类间最大值。
- A2-source-rho 判定阈值定义为 tau_rho = 1.5 * rho_s。系数 1.5 是从 v3.3 tau=1.5*tau_s 的预先固定裕量迁移而来，属于**本次新登记的工程设定**，不是历史 v1 原公式，也不是 v3.4 原有拒识阈值。
- A2-target-Otsu 对照仍按 v3.4：对目标簇 e_j 取 log 后用同一 otsu_split 得到阈值。
- 两臂仅改变已知/未知阈值来源，其余预处理、K0、能量距离、fallback、rho_s 未知簇合并和 T_eval 最近中心推断完全一致。
- 结果标题和论文表述必须使用“A2-source-rho (统一源域拆半尺度阈值)”；不得写成“原始 LOIO v1 阈值复现”。

为保留历史可比性，可在电机/齿轮箱 M（只有在确认每个已知类至少有两个独立 installation 后）额外计算 LOIO tau_s 作为**非主分析的历史诊断列**；不得与 HUST 的 rho_s 主结果混合做总体胜负结论。

## 4. 必须记录与验证

每次运行保存 rho_s 及每类 KMeans 两半样本数、能量距离、seed、tau_rho、目标 Otsu 阈值、Otsu 分割簇数、fallback 记录。若任一类 KMeans 子簇为空，按预注册的确定性失败处理（该运行 incomplete），不得重抽 seed 直到成功。

## 5. 解释边界

该 A2 设计回答“统一源域拆半尺度阈值 vs 目标域 Otsu”的比较，不回答“历史 LOIO v1 阈值在 HUST 上的表现”。tau_rho=1.5*rho_s 是新假设，必须与 A2 其他对比一起报告，不可伪称为已验证的历史规则。
