# 比较登记 cmp-cs-v1:方法 v1 与 E0′、OVANet、MFCL(100 % → 50 %)

写定时间:2026-12-05T15:16Z(UTC,沙箱时钟)。**在任何基线的真实数据运行之前写定**。写定之前只在合成随机数据(与 cs 划分同形状)上跑过基线代码,用于检查程序和计时;没有任何基线在 cs 划分上运行过。方法 v1 已在 `freeze_method_v1.md` 冻结。75 % 数据保持封存,本比较的代码与文档不读、不引用任何 75 % 路径。

## 1. 比较对象

| 名称 | 内容 |
|---|---|
| 方法 v1 | 设计 v3.4 OT,K = 10,合并开启(`freeze_method_v1.md`);结果取 `v34-cs/runs/*.json` 的 `K10.OT.eval`,不重跑 |
| E0′ | GCD 式:对比学习 1-D CNN(频谱输入)+ 半监督 k-means,用目标 T_adapt(code-da-v1 的 Bg4 命令行 + `--use-adapt`) |
| OVANet | code-da-v2-1 `baselines_da1.py` 的移植(A2 / A2.1 设置) |
| MFCL | Chen 等 2026(MSSP 242:113667)官方代码的移植 |
| 下界 v1-noTA | 方法 v1 去掉目标域统计量对齐(第 6 节),沙箱内计算 |

**不做任何超参数调整**:基线只用下面写明的默认值,不用目标域标签选择任何东西,也不用 T_eval 选模型(取最后一步的模型)。

## 2. 数据与运行

- 6 个跨工况划分 `data-cs-v1/splits/cs_{C1,C2,C3}_fold{a,b}.npz`(sha256 见 freeze_method_v1.md 2.2)。用户电脑上用 float16 交付副本合并得到的 `cs_*_f16.npz`(第 8 节);基线读入后转 float32。
- 训练可用:源域(有标签窗口 = 划分文件的 `lab_src`,C1 每类 48 个,C2、C3 每类 40 个;其余源域窗口无标签,含未知类)+ 目标域 T_adapt(`part_tgt == 0`,无标签)。**只在 T_eval(`part_tgt == 1`)上评估**,T_eval 不参与训练、校准、阈值或聚类拟合。
- **所有方法用同一个有标签集合 `lab_src`**(与方法 v1 相同)。这是对 E0′ 与 OVANet 移植的一处改动:它们原来在程序内按"每类 10 %、按安装均分"自己抽标签;C1 的数量相同(48 / 48),C2、C3 原规则会给 48 / 32,`lab_src` 是 40 / 40。原抽样仍然执行一次(只为保持随机数流不变),结果被 `lab_src` 替换。
- 种子 0、1、2;3 个基线 × 6 划分 × 3 种子 = **54 个运行**,在用户 GPU(RTX 2060 6 GB)上运行;沙箱只做冒烟和计时。
- 每个运行写 `runs_cmp/<标签>/pred_cmp.npz`:T_eval 每个窗口(按划分文件中 `part_tgt == 1` 的顺序,另存 pool_index 供核对)的最终类别:已知类标签 0 / 1,或未知类别 100 + j。还有 `run_info.json`(秒数、代码与数据 sha256、库版本)。**不在用户电脑上计算任何指标**;指标在沙箱里由同一评估器计算(第 5 节)。

## 3. 基线的忠实配置与改动

### 3.1 E0′
- 代码:code-da-v1 / code-da-v2-1 的 `m2_paderborn_kr.py`(sha256 `e86d3c0e737616eeb948e59e7941b67c1c8514c6995af7f170fd2bc991383005`)复制为 `m2_paderborn_kr_cmp.py`,只加两处(差异全文见 `e0p_patch.diff`):
  1. `--lab-key train_lab_src`:在原标签抽样之后,把有标签集合换成 `lab_src`(见第 2 节);
  2. `--save-feat-all`:每个种子都写特征文件 `feat_gcd_PADERBORN_seed<N>.npz`(原来只写种子 0),供 3.4 的次要规则使用。
  不加这两个参数时行为与原文件相同。`kr_modules.py`(`7dfe0e59…`)、`gpu_runtime.py`(`ea887065…`)不改。
- 命令行 = code-da-v1 README 的 Bg4:`--known 0,1 --unknown 2,3,4 --steps 1500 --warmup 300 --sup-steps 600 --k-score denergy --energy-T 0.05 --unk-init kr --known-subcenters 2 --guard-expand 0.2 --label-balance-key train_installation --label-record-key train_measurement --record-key train_installation --refresh-every 300 --gate-gamma 2 --input spec --norm window --mode generic --contrast plain --vmd-bank none --known-guard 0.4 --guard-group-key train_installation`,再加 `--use-adapt --eval-part T_eval`(A1-D6:600 步监督 + 1500 步对比;对数谱输入,窗口标准化)。
- 数据格式:`cs_adapter.write_e0_npz` 把 cs 划分写成该脚本读取的 da-v2 格式(X_train = 源域,X_val = 全部目标窗口,val_part = part_tgt,train_installation / train_measurement / train_recording 等元数据)。**不写 val_* 元数据**:cs 划分里源域与目标域窗口数相同,原脚本按长度区分 train / val 元数据,会把 val_* 当成 train 元数据。于是 T_adapt 行的安装名为 'NA'。这不改变 E0′ 的行为:安装名只用于有标签窗口(全在源域)的抽样与扰动统计(nuisance stats),以及 known-guard 的"同安装不可作参考"屏蔽;da-v1 里目标安装与源域安装本来就不同名,屏蔽从不作用于 T_adapt 行,'NA' 保持了这一点(若用 cs 里的原名,目标安装与源域同名,反而会改变屏蔽)。
- 输出:E0′ 本身给出未知窗口的簇编号(半监督 k-means 的 3 个未知中心;`--unknown 2,3,4` 使未知中心数 = 3,即 E0′ 也知道真实未知类数)。**主规则用它的原生输出** `raw_V`;次要规则(只描述)见 3.4。

### 3.2 OVANet
- 代码:code-da-v2-1 的 `baselines_da1.py`(`9c049f95…`)、`etf_da.py`(`cb4c644b…`)、`da_common.py`(`f04306b9…`)、`kr_modules.py`、`gpu_runtime.py`,**全部不改**;`cmp_run.py` 调用 `run_ovanet`。唯一的改动是运行时把 `da_common.balanced_labels` 的返回值换成 `lab_src`(原函数仍先执行一次)。
- 设置(A2 / A2.1):编码器 SpecEnc(与 E0 相同的对数谱 1-D CNN,64 维;谱统计量来自源域 + T_adapt),C1 余弦分类器(2 类),C2 一对多分类器(2 × 2),温度 0.05,multi(目标熵权重)0.1,阈值 0.5,Adam 1e-3 / wd 1e-4 / 余弦退火,1500 步,批 128 = 32 有标签 + 96 无标签(源域其余窗口 + T_adapt),强增强 STRONG_P,批生成器种子 = 种子 + 10000。
- 未知聚类:k = 3(第 4 节),在 64 维编码器特征上(移植中的 `rule_kmeans`)。

### 3.3 MFCL
- 来源:官方仓库 github.com/ChnGuiping/MFCL,提交 `e94a39240b5794d4756b72e7451953eea5419c83`(沙箱副本 `.work/code` 中 MFCL.py、alignment/osbp.py、alignment/loss.py、datasets/sequence_aug.py、models/digits.py、modules/grl.py 与之逐字节相同);阅读笔记 `paper-reading/notes/02_Chen2026_MFCL_跨域开集故障诊断.md`。官方仓库的数据读取 `datasets/SDUST.py` 不完整,不能直接运行。
- 移植文件 `mfcl_port.py`;增强 `datasets/sequence_aug.py` **原样**复制为 `mfcl_sequence_aug.py`。
- **保留的部分(按官方代码,论文与代码不一致处以代码为准):**
  - 网络:LeNet 1-D 主干(Conv1d k = 64、16、5、5,BN,ReLU,AdaptiveMaxPool1d(4),256 维)+ 瓶颈 Linear(256, 256)-BN-ReLU + 线性头(C + 1 = 3 类);域判别器 256-1024-1024-1(BN,Sigmoid)。
  - 6 个损失全部保留:L_sce(源域交叉熵)、L_adv(DANN,WarmStart GRL,alpha 1,max_iters 1000)、L_prt(源域原型熵,EMA 0.5)、L_tcl(目标弱 / 强视图 SimCLR,SupConLoss 温度 0.3,base 0.07)、L_sal(分离对抗,GRL 在特征与分类头之间,代码中的 esl / bce_loss)、L_ucl(未知感知一致性,目标原型修正伪标签,已知 / 未知分组,权重 0.5 / 0.25 / 0.25,代码中的 csl)。总损失 `sce + esl + csl + 0.5 (prt + adv + ctl)`。
  - 增强:原始视图 = 0-1 归一化;两个强视图 = 高斯噪声(SNR 3–30 dB)、时间遮挡、增益、平移、翻转、衰落、0-1 归一化(官方参数和概率)。
  - 优化:SGD 动量 0.9、Nesterov、wd 5e-4;参数组学习率 主干 0.1 × 、瓶颈 / 头 / 判别器 1 ×,LambdaLR `0.001 · (1 + 0.0003 i)^(-0.75)`(按迭代);批 32;**50 个 epoch × 500 次迭代 = 25000 次迭代**,前 6 个 epoch(`epoch > 5` 才进主阶段)只有 L_sce + 0.5 L_tcl(官方 argparse 默认值;论文写 75 个 epoch,按代码默认 50)。
  - 代码中的特殊写法照样保留:每个 epoch 开始时原型随机重置;源域原型有一行未知类(一直是随机值);L_ucl 先 softmax 再进 cross_entropy;logits(非概率)乘原型权重;bce 的目标不 detach;特征扰动视图用 Dropout(0.1)。
  - 推断:原始视图,C + 1 类 argmax,第 C + 1 类 = 未知(无阈值)。
- **改动(全部):**
  1. 输入通道 1 → 4(第一层卷积 in_channels = 4;唯一的结构改动)。窗口长度 2048 与论文相同。0-1 归一化按官方变换对整个 (4, 2048) 窗口一起做(4 个通道共用最小值、最大值)。
  2. 源域数据流 = `lab_src` 窗口(80–96 个),目标数据流 = T_adapt 窗口(869–1371 个)。**其余无标签源域窗口不用**:MFCL 没有"无标签源域"的输入,放进目标流会破坏域对抗损失的源 / 目标标签。
  3. DataLoader(shuffle、drop_last、批 32)换成进程内等价的打乱批迭代器(无工作进程);官方 SDUST 训练加载器的参数缺失,shuffle = True、drop_last = True 是假设。源域的两个强视图官方会算但从不使用,这里不算(只影响随机数消耗)。
  4. 不做每个 epoch 的目标测试集验证,也不保存"最好 epoch";用最后一次迭代后的模型(官方按目标测试集 H 选最好 epoch,等于用测试标签选模型)。
  5. 随机种子:random、numpy、torch 都用运行种子(官方脚本不使用 --seed)。cudnn 用 deterministic、benchmark 关闭(官方 benchmark = True)。
  6. 去掉判别器准确率诊断(不参与损失);`.cuda()` 换成设备变量。
  7. 未知聚类 k = 3(第 4 节),在 256 维瓶颈特征上。
- **不能复现的部分:** 官方训练数据加载参数(见改动 3);论文报告的结果是否为最好 epoch(笔记第 8 节第 7 条)无法确定,本比较一律用最后 epoch。除此之外 6 个损失和网络都已复现。

### 3.4 只拒识方法的未知聚类规则
- OVANet、MFCL 只给出"已知类 / 未知":**k-means(k = 3,n_init = 10,random_state = 种子)拟合在该方法判为未知的 T_adapt 窗口的编码器特征(L2 归一化)上,T_eval 中判为未知的窗口归到最近的中心**(`da_common.kmeans_unknown`)。
- **k = 3 等于真实未知类数,这是基线相对方法 v1 的优势**(方法 v1 不知道未知类数,它的未知类别数由合并规则决定,K = 10 时 3–8 个)。E0′ 的原生输出同样用了 3 个未知中心。
- 若某运行判为未知的 T_adapt 窗口少于 3 个,无法聚类:**该运行的未知聚类准确率与 NMI 记为 NaN**(不是无效运行;H、已知准确率、未知召回照常有效)。
- E0′:主规则用原生输出;另用同一 k = 3 规则(E0′ 判为未知的 T_adapt 窗口的 64 维标准化特征)作次要规则,只描述、不判定。

## 4. 未知类别的计数
最终类别:已知类 0 / 1,或未知类别 100 + j。基线的未知类别数 = 3(k-means 或 E0′ 的 3 个未知中心);T_eval 中没有窗口的类别也计入类别数,但不影响匈牙利匹配的准确率。

## 5. 评估(所有方法同一个评估器)
- 评估器 `sandbox_tools/evaluate_cmp.py` **直接 import `v34-cs/v34.py` 的 `evaluate_g`**(只读,sha256 见冻结文件),即产生方法 v1 数字的同一函数:已知准确率(微平均)、未知召回、H(两者调和平均)、未知聚类准确率(未知类别 × 3 个真实未知类的匈牙利匹配,多出的类别计为错误,分母 = 真实未知窗口数)、NMI(最终类别 vs 真实标签)。最终类别转换成 evaluate_g 的输入:伪簇 0 → 已知 0,伪簇 1 → 已知 1,伪簇 2 + j → 未知组 j。
- 方法 v1 的逐窗口预测由 `freeze_method_v1.md` 第 3 节的导出得到,评估器在它上面必须**完全复现** json 中 18 个 `K10.OT.eval` 的 5 个指标(否则评估器不能用,如实报告)。
- 对齐核对:预测文件的 T_eval pool_index 必须与划分文件逐个相同,否则该运行记为无效(技术失败)。

## 6. 下界 v1-noTA(在本文件写定之后才计算)
**定义:** 与方法 v1 完全相同(同一特征、对数、K = 10 的 k-means 在 T_adapt 上、能量距离、Otsu、第 3/4 步、ρ_s、合并、最近中心推断、种子),**只把两处用到目标域统计量的步骤换成源域统计量**:
1. 标准化:T_adapt 与 T_eval 都用**源域**的均值、标准差(方法 v1 用 T_adapt 的);
2. 去偏移:三部分都减去**源域**均值(标准化后的源域均值,数值上为 0 向量)再 L2 归一化(方法 v1 对目标数据减 T_adapt 均值)。
它仍然用无标签 T_adapt 做聚类和簇级判定(这是发现未知类的步骤,不是域对齐),所以它衡量的是"目标域统计量对齐"这一步的作用,不是"完全不用目标数据"。实现 `sandbox_tools/lb_notarget.py`:只读 import v33.py / v34.py,只替换输入的标准化与去偏移;预测文件交给同一评估器。

## 7. 比较与判定
- 比较行:方法 v1 − E0′、方法 v1 − OVANet、方法 v1 − MFCL;另报 方法 v1 − v1-noTA。按 (划分, 种子) 配对,共 18 对(方法 v1 的种子 s 与基线的种子 s 配对;种子之间没有其他联系)。
- **判定指标:H(主)**;未知聚类准确率(次,注意 3.4 的 k = 3 优势)。已知准确率、未知召回、NMI 只描述(给出同样的差值与区间)。
- 区间:每个划分先对可用种子取平均,得 6 个划分级配对差;划分级自助 10000 次,`np.random.default_rng(0)`,百分位 95 % 区间(与 v3.3 / v3.4 的 `boot` 相同)。另报 18 对中差值 > 0 / = 0 / < 0 的个数。
- 写法:**区间下限 > 0 才写"方法 v1 优于 X"**;上限 < 0 写"X 优于方法 v1";否则写"未见差异"。不做多重比较校正(4 个比较 × 2 个判定指标),如实说明。
- 未知聚类准确率为 NaN 的运行(3.4)在该指标的比较中按完全案例处理(去掉该对);某划分 3 个种子都是 NaN 时该划分不进入区间计算,如实报告划分数。
- 结论必须同时写明:方法 v1 的 K = 10 是看过开发结果后选的(冻结文件第 1 节),而基线得到了真实未知类数 k = 3;两者方向相反的偏差都要写。

## 8. 交付数据
- 用 data-cs-v1 已有的 float16 分卷(`data-cs-v1/delivery/parts/cs_*_f16.npz.part*`,每卷 < 45 MB),只取 6 个划分(不含窗口池),复制到 `cmp-cs-v1/data_delivery/`,合并脚本检查每卷和合并文件的 sha256。float16 与 float32 原文件的最大绝对差 0.0075 g;对三个基线实际输入(窗口标准化 / 对数谱 / 0-1 归一化之后)的影响在沙箱中测量并在报告中给出。

## 9. 无效运行
- **只有技术失败**算无效:异常退出(退出码 ≠ 0)、日志中出现非有限数(nan / inf / FloatingPointError)、`pred_cmp.npz` 缺失或格式不对、T_eval 对齐核对失败。记入 `invalid_runs_cmp_v1.csv`,批处理继续。
- **绝不因为 H 低而重跑**;低 H、全部判已知、全部判未知都是有效运行。
- 无效运行不自动重跑。断电、手动 Ctrl+C 中断的运行没有输出文件,重新启动批处理时会从头再跑一次;这类中断请告诉我,我记入报告。
- 比较以完全案例为主;若有无效运行,另报敏感性分析(基线的无效运行 H 记 0,这对方法 v1 有利,如实说明)。

## 10. 声明
所有基线结果**只在本文件、`freeze_method_v1.md` 和代码清单 `code/code_manifest_cmp_v1.json` 推送之后才查看**。沙箱里的 40 步冒烟运行和 CPU 计时运行不计算、不查看指标(计时运行的预测文件在取得秒数后删除);用户 GPU 上的 40 步检查运行的结果没有意义,不进入比较。
