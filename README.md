# v1 完整代码（数据加载、预处理、判定、聚类、评价）

| 文件 | 内容 |
|---|---|
| ab_frozen.py | 冻结的 v1 函数：deshift、能量距离、Otsu、match_OT（含回退第 3、4 步）、rho_source、合并、评价。与 experiment 分支 code/ab_frozen.py 逐字节相同 |
| v1_data.py | 从 ab_{pump,motor,gearm,hust}.npz 读特征并按域标准化；预测阶段不读 ya / ye |
| v1_predict.py | 无标签预测，调用顺序与 ab_frozen.decide 相同 |
| run_v1.py | 先预测并落盘，再读标签评价 |
| reference_v1.npz | 沙箱算出的 144 个运行的 T_eval 预测（只有预测，没有标签） |

沙箱（Linux）核对：144 / 144 个运行与 reference_v1 逐样本一致。不含齿轮箱 H。

## 本地核对
    $PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
    $env:OMP_NUM_THREADS="4"
    & $PY -W ignore "<本文件夹>/run_v1.py" --data D:/ab/data --out "<本文件夹>/out" --check "<本文件夹>/reference_v1.npz"
应显示 reference check: 144/144 identical。只用 CPU。若 D:/ab/data 里没有 ab_*.npz，用
    Get-ChildItem D:\ab -Recurse -Filter ab_*.npz | Select-Object FullName

## 集成时需要注意（针对 experiment/v1-baseline-ablation-audit @ e7c7b4e）
1. **assert_msp_non_degenerate 会拒绝正确的分类器。** 两类样本数相近时，平均 P(类0) 和 P(类1) 都约 0.5，mean gap ≈ 0。实测 100 个样本、两类各一半、全部分对，仍报 degenerate。现有单元测试的数据几乎全是类 0，没测出来。建议改为检查 std(P[:,1])，删掉 mean gap 条件。
2. **标签隔离：** ab_frozen.decide 内部读取 ye 计算指标，预测阶段不要直接调用它，用 v1_predict.predict。
3. **预处理一致性：** 用 AF.deshift（分母加 1e-12），不要换成 audit_helpers.l2_normalize，两者不是逐位一致。
4. **A1 需要在冻结前写清：** v1 有两处按域处理，一处是按域 z-score，一处是 deshift 里的按域中心化。"去掉按域标准化"是否两处都去掉，登记第 5 节没有说明。
5. 单样本的已知类判定没有 match_OT 的回退第 3、4 步，A3 与 v1 的差别不只是"距离粒度"，应在登记中写明。
6. 电机、齿轮箱 M、HUST 的数据已多次用于开发，结果应称为开发数据上的审计，不是独立确认。
