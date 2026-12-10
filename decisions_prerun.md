# v40-cs:运行前写定的实现决定(在正式运行之前写定)

写定时间:**2026-12-10T12:13:09Z(UTC,沙箱时钟)**。正式运行(`v40.py`,18 个作业)在本文件写定之后才开始;之后不按结果修改本文件第 1–30 条。运行中若出现程序错误需要修补,在文末"运行后补记"中如实记录。

## 0. 规格与环境
- 规格:`/projects/sandbox/design-v3/addendum_v4_0.md`,sha256 `2d60c1284dfc3dfa731a0b69dedbe1fc5fbc057b1846fb31e8a69b38355d2eb4`,开始前用 sha256sum 校验一致。本地 design-v3 不是 git 仓库,无法在本地核对提交 e727976,只核对了哈希。
- 环境:CPU;Python 3.11.15,numpy 2.4.6、scipy 1.17.1、scikit-learn 1.9.1(与方法 v1 冻结时相同版本),torch 2.15.0+cpu;全部安装在 `v40-cs/pk`,结束时删除。
- 不读 raw-bruinsma 和任何 75 % 数据;划分文件经 feat-cs-v1 `assert_allowed` 检查。不 push。

## 1. 复用(只读,不修改,不写字节码)与哈希
| 文件 | sha256 | 用到的部分 |
|---|---|---|
| v34-cs/v34.py | dcbc4793… | rho_source、subsamples、match_OT、merge_unknown、evaluate_g、cluster_decision_acc |
| v33-cs/v33.py | 059397bc… | load(方法 v1 的输入与标签)、norm、deshift、energy_matrix、nearest、comp |
| feat-cs-v1/baseline.py、common.py | 590d7fef…、fd2637a0… | 经 v33.load 间接使用;assert_allowed |
| cmp-cs-v1/sandbox_tools/evaluate_cmp.py | abd66949… | evaluate_final(公共评估器)、boot、compare(划分级自助,10000 次,default_rng(0)) |
| cmp-cs-v1/code/gpu_runtime.py | ea887065… | vectorized_aug(直接 import) |
| cmp-cs-v1/code/m2_paderborn_kr_cmp.py | 44cd3ced… | `block`、`log_spectrum`、`SpecEnc`:用 ast 从源文件取出原文、exec(该模块 import 时会解析命令行并加载数据,所以不能直接 import);`--norm window` 的 z-score lambda 逐字复制为 `zn`;强增强 p = dict(shift=256, scale=0.2, noise=0.1, mask=0.10)(第 983 行);log 谱统计量计算方式按第 422–426 行 |
| kr_modules.py、enc-cs-v1/enc.py | — | 未用(SpecEnc 不依赖它们) |
| 数据 | features_cs_v1.npz 9bdcc677…、kept 8562ea53…、6 个划分文件与 freeze_method_v1.md 所列哈希一致 | |

用户给的路径 `code-cmp-cs-v1` 在本地不存在,按指示用 `cmp-cs-v1/code` 里的文件。

## 2. 复现核对(已在写定前完成,只跑方法 v1 本身)
2. `repro_check.py`:本实现的判定流程 `v40.method_v1` 输入方法 v1 自己的 x̃,18 个运行的 `evaluate_g` 全部键(5 个指标 + 未知类别数等)与 `v34-cs/runs/*.json` 的 `K10.OT.eval` **逐项完全相等(差值 0)**,K = 10 簇纯度、e_j 完全相等,逐窗口最终预测与 `cmp-cs-v1/method_v1_preds` 完全相同(`repro_check.json`,ALL EXACT: True,OMP_NUM_THREADS = 1)。这是方法 v1 的复现,不是 v4.0 臂的结果。正式运行中每个作业再算一次 V1REPRO,汇总时再核对一次。
3. 方法 v1 的比较数字取 `v34-cs/runs` 的 `K10.OT.eval`(冻结结果);V1REPRO 只作核对。

## 3. 数据与"预训练不读标签"
4. 每个 (划分, 种子):方法 v1 输入用 `v33.load`(222 个特征,LOGSET 取对数,源域用全部源域窗口统计量、T_adapt/T_eval 用 T_adapt 统计量标准化,不做 L2)。波形从同一划分文件只读 `X_src`、`X_tgt` 和 `part_tgt`(T_adapt / T_eval 分区标志,不是类别标签);行顺序与 v33.load 的 Xs / Xa / Xe 相同(断言长度一致)。
5. 预训练池 = 源域全部窗口(2240 个,有标签和无标签都在内)+ T_adapt。`pretrain_P1` / `pretrain_P2` 的参数只有输入数组和种子;标签数组(y_src、lab_src、y_tgt)在同一进程里由 v33.load 读入,只用于其后的方法 v1 判定(源域有标签原型、ρ_s)和评估/诊断,从不传给预训练函数。T_eval 不进入预训练,也不进入任何统计量(P2 的 log 谱统计量只用预训练池)。

## 4. P1(3.1)
6. 编码器:Linear(222,256)–ReLU–Linear(256,128)–ReLU–Linear(128,64);输出层后无激活,无 BatchNorm。z = 64 维输出。
7. 投影头(P1、P2 相同):Linear(64,64)–ReLU–Linear(64,32)。
8. 增强(每个视图独立):先对每个特征加 N(0, 0.1²),再每个样本**恰好随机置零 round(0.2 × 222) = 44 个特征**(置零的是加噪后的值,不做 1/(1−p) 放大)。"随机置零 20 %" 按"恰好 20 % 的特征"实现。
9. 每步:从预训练池**不放回**均匀抽 256 个(批内不重复,避免同一窗口自成负样本;跨批独立);两个视图拼成 512 行一次前向。
10. NT-Xent:投影输出 L2 归一化,余弦相似度 / 0.1,排除自身,正样本为另一视图,对 2N 个锚点取交叉熵平均(标准 SimCLR)。
11. Adam(lr 1e-3,weight_decay 1e-4,即 torch Adam 的 L2 形式,与 E0 相同),作用于编码器 + 投影头;学习率恒定(规格未写调度,不加);1000 步。
12. 输入是 float32 的方法 v1 标准化特征(v33.load 的 Xs、Xa)。

## 5. P2(3.2)
13. 前端:逐窗口逐通道 z-score(`zn`,与 E0 `--norm window` 相同);增强作用在 z-score 后的波形上(与 E0 相同),再进 SpecEnc(内部 periodic Hann 窗 → rfft 幅值 → log(·+1e-6) → 用固定的逐通道逐频点均值/标准差标准化 → 1-D CNN,含 BatchNorm,输出 64 维)。
14. 固定的 log 谱均值/标准差(标准差下限 1e-3):用预训练池(源域全部 + T_adapt,z-score 后、不增强)计算,与 E0′(`--use-adapt` 时 XTR = 源域 + T_adapt)相同。
15. 增强:`gpu_runtime.vectorized_aug(x, p)`,p = E0 强增强;两个视图各自独立调用一次;用 torch 全局随机流。
16. 每步不放回均匀抽 128 个,两个视图拼成 256 行一次前向(BatchNorm 统计量按 256 行计算);NT-Xent 温度 0.1;Adam 1e-3 / 1e-4,恒定学习率;1500 步。
17. 嵌入:`enc.eval()`(BatchNorm 用滑动统计量),不增强,z = SpecEnc 的 64 维原始输出(**不**做 E0 `feats_gpu` 里的 F.normalize;规格第 4 节规定之后按域标准化)。P1 同样取原始输出。

## 6. 种子与线程
18. 每个运行:`torch.manual_seed(运行种子)` 分别在 P1、P2 建模前调用(P1、P2 各自从同一种子开始);k-means、能量距离抽样、ρ_s 的种子 = 运行种子(方法 v1 流程原样)。
19. P1cat 与 P1 用同一个 P1 编码器(同一次预训练);P2cat 与 P2 同理。每个运行共 2 次预训练。
20. 并行:multiprocessing spawn,**6 个进程 × 每进程 1 个 torch 线程**,OMP_NUM_THREADS = 1(与复现核对相同);18 个作业正好 3 轮。torch 数值与线程数有关,本结果对应 1 线程。
21. 计时(写定前在**合成**的同形状数据上测得,3611 个 4 × 2048 窗口):P2 预训练 1 线程 0.298 s/步(1500 步约 447 s),2 线程 0.170 s/步(约 255 s);嵌入 4480 个窗口约 1 s。预计总墙钟约 25 分钟。

## 7. 第 4 节(接方法 v1)
22. z 先按域标准化(源域:全部源域窗口的均值/标准差;T_adapt 与 T_eval:T_adapt 的均值/标准差;标准差为 0 时取 1,同 v33.load),再 `v33.deshift`(各域减本域均值、T_eval 减 T_adapt 均值,L2 归一化),得 z̃。
23. 拼接臂:[v33.norm(x̃), v33.norm(z̃)] 拼接(222 + 64 = 286 维)后再 L2 归一化;x̃ 是方法 v1 去偏移、L2 归一化后的输入。拼接结果**直接**作为方法 v1 流程的表示(不再做标准化/去偏移,两块已各自按域处理)。等权 = 两块各为单位向量,不另加权重。
24. 之后完全是方法 v1:K = 10 KMeans(n_init 10)、V 统计量弦距离能量距离(每簇 ≤ 300)、Otsu + 第 3/4 步保护、ρ_s 合并、T_eval 判给最近中心。函数为 v34/v33 原函数,不改动;最终类别再经 cmp_v1 公共评估器 `evaluate_final` 计算,程序内断言与 `evaluate_g` 相同。

## 8. 评估、比较与判定(第 5 节)
25. 指标:H(主指标)、已知准确率、未知召回、未知聚类准确率、NMI,公式 = cmp_v1 评估器。
26. 比较:每个臂 − 方法 v1,配对 18 个运行;每个划分先对 3 个种子平均,得 6 个划分差,`evaluate_cmp.boot`(划分级自助 10000 次,default_rng(0),百分位 95 %)。另报 >0 / =0 / <0 次数与每划分差。
27. **判定写法只用于 H**(规格第 5 节的主指标,也是是否交付 GPU 的依据):下限 > 0 写"优于方法 v1";上限 < 0 写"不如方法 v1";否则"未见差异"。其他 4 个指标给出同样的区间并按同一规则标注,但注明为**次要/描述**,不参与交付决定。P1cat − P1、P2cat − P2 只描述。不做多重比较校正(探索阶段)。
28. **交付规则的解读(事先写定):** 某臂 H 判定为"优于方法 v1",才建议把该编码器交付 GPU 做更大规模实验;否则不建议(可如实写出点估计方向,但不作为交付依据)。
29. 诊断(T_adapt 标签,不参与任何判定):
   - K = 10 簇纯度 = Σ_簇 多数类窗口数 / T_adapt 窗口数(= v34 run_K 的 purity)。
   - e_j 的 AUROC:簇的真实类型 = T_adapt 多数类属于已知类(已知簇)或不属于(未知簇;平局取编号小的类,同 v34);分数 = e_j(越大越像未知),`roc_auc_score(是否未知簇, e_j)`,按簇计(不加权)。某运行只有一种簇时记为 NaN,均值只对有限值取,并报告个数。
   - 同类跨域中心余弦:在送入方法 v1 的表示上,cos(源域有标签类 c 窗口均值, T_adapt 真实类 c 窗口均值),对两个已知类平均;另报异类(源域 c vs T_adapt c′)余弦作对照。
   - 另报簇级判定准确率(v34.cluster_decision_acc)、ρ_s、未知类别数。
   - 方法 v1 的同样诊断取自 V1REPRO(与冻结结果相同的流程)。
30. SSL 损失曲线:每步记录;报告起点(前 10 步均值)与终点(最后 50 步均值),18 个运行的均值与范围。

## 9. 只跑一次
- 正式运行前只做了:合成数据冒烟测试(`smoke_synthetic.py`,通过);同形状合成数据计时(`time_p2.py`);真实数据**仅形状**冒烟(C1_folda,P1/P2 各 3 步预训练,只检查嵌入形状与有限性,没有运行判定流程、没有计算任何指标);方法 v1 自身的复现核对(第 2 条)。
- 汇总脚本 `summarize.py` 在运行后编写,只做第 25–30 条的计算。

## 运行后补记
- **两次启动失败(技术原因,没有产生任何结果):** 12:14:08Z 与 12:16:22Z 两次以后台方式启动 `v40.py 6 1`,沙箱在 shell 调用结束时终止了子进程;两次都在第一个作业完成之前被终止,`runs/` 没有任何文件,没有看到任何指标(日志 `logs_run_aborted_attempt0.txt`、`logs_run_aborted_attempt1.txt` 只有启动行)。
- **唯一的修改:** 为了在单次 shell 调用(≤ 30 分钟)内前台完成,给 `v40.py` 的 `__main__` 加了可选的作业切片参数("a:b")和"已有结果则跳过";不影响任何计算(每个作业自己设种子和线程数)。修改后 `v40.py` sha256 `df9ba82dc745…`(修改前 `c35769b5d372…`)。第 1–30 条未改动。
- **正式运行:** 分 3 批前台执行,每批 6 个进程 × 1 线程:12:18:50Z–12:28:43Z(作业 0–5)、12:28:50Z–12:38:45Z(6–11)、12:38:52Z–12:48:34Z(12–17),总墙钟约 29.7 分钟;没有程序错误,没有重跑任何作业。日志 `logs_run_part{1,2,3}.txt`。
- 运行中 V1REPRO 再次与 v34-cs 冻结结果逐项完全相同。
- 运行后复核:所有被复用的文件 sha256 不变。`summarize.py` 在运行后编写,一次执行。
- 2026-12-10T12:49:34Z 删除 `v40-cs/pk`。
