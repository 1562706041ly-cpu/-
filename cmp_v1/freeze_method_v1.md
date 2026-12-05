# 方法 v1 冻结文件(cmp-cs-v1 第 1 步)

写定时间:2026-12-05T15:05Z(UTC,沙箱时钟)。**本文件在任何基线(E0′、OVANet、MFCL)的真实数据运行之前写定**;写定时沙箱里还没有任何基线代码在 cs 划分上运行过,也没有看过任何基线在 cs 划分上的结果。

## 1. 方法 v1 的定义

**方法 v1 = 设计 v3.4 的 OT(Otsu 簇级判定 + 未知簇合并),K = 10 固定**,与 `/projects/sandbox/v34-cs` 中实际运行的实现完全相同:

- 规格:`design-v3/addendum_v3_4.md`(sha256 `00647366b730133e1d7216b5329358a78224f9481066049a9698080ec2c0352d`);运行前实现决定:`v34-cs/decisions_prerun.md`(第 1–21 条)。
- 输入:feat-cs-v1 的 222 个保留特征(`kept_features_cs_v1.json`),LOGSET 中的特征取对数;源域、T_adapt 各自按本域统计量标准化(T_eval 用 T_adapt 的统计量);去偏移(各域减本域均值;T_eval 减 T_adapt 均值)后 L2 归一化。
- 聚类:KMeans(K = 10,n_init = 10,random_state = 种子)在 T_adapt 上。
- 判定:e_j = min_c E(j, c)(弦距离 V 统计量能量距离,每簇最多 300 个窗口,`default_rng(种子)` 抽样);log e_j 上 Otsu 阈值;第 3 步(每个已知类至少一个簇)、第 4 步(至少一个未知簇)按 decisions_prerun.md 第 5、6 条。
- 未知簇合并:**开启**。ρ_s = 源域每个已知类有标签窗口 KMeans(2, n_init = 10) 两半的能量距离的最大值;平均连接,共表型距离 ≤ ρ_s 合并。
- 推断:T_eval 窗口判给欧氏最近的 k-means 中心,继承该簇的判定 / 合并后的未知组。
- 种子 0、1、2;6 个划分 cs_{C1,C2,C3}_fold{a,b};其他阈值与常数(NSUB = 300、EPS = 1e-12 等)全部按 v34.py / v33.py。
- 运行环境(决定数值的库版本):Python 3.11.15,numpy 2.4.6,scipy 1.17.1,scikit-learn 1.9.1,CPU。

### 关于 K = 10 的如实说明
K = 10 是在开发阶段**看过 v3.3、v3.4 在 100 % → 50 % 上的结果之后**选定的(v3.4 同时跑了 K = 5、10、15,K = 10 的 H 最高)。**目前没有可部署的 K 选择规则**。因此方法 v1 在 50 % 开发数据上的数字含有"按结果选 K"的乐观偏差;这一点在比较结论中必须写明。基线没有这种按结果的选择(只用默认超参数)。

## 2. 决定方法 v1 输出的文件(sha256)

### 2.1 代码(实际执行的)
| 文件 | sha256 |
|---|---|
| `v34-cs/v34.py` | `dcbc4793d88bb415224745a08b51a063391de37fb58b0478b56f76e71483ffbd` |
| `v33-cs/v33.py`(v34.py 只读 import:load、deshift、energy、energy_matrix、nearest、comp、evaluate 等) | `059397bc1c75a1900dd4ebc137e15635e825b47caa0decf24ed1ab20cf220a44` |
| `feat-cs-v1/baseline.py`(v33.load 内 import:LOGSET、kept、F_all、names、DOMAIN) | `590d7fef820ec11d1e5dc437c4a5f01cda61968e2781956112cbf1e725caa1e7` |
| `feat-cs-v1/common.py`(SPLITS、assert_allowed) | `fd2637a0d05f34aa7094db7409e831a6f7f304b536685e76c52abc78ac21365f` |

### 2.2 数据
| 文件 | sha256 |
|---|---|
| `feat-cs-v1/features_cs_v1.npz` | `9bdcc67d247613075893780b5aa16608504f246d7f2ea049a7ef7c3f8b1fefb5` |
| `feat-cs-v1/kept_features_cs_v1.json` | `8562ea53e6272af1f2e94de13469e8237c2fcbe53e3f7394b0d7ea5275224f29` |
| `data-cs-v1/splits/cs_C1_folda.npz` | `dbae16f4fd44d55cc09517580dd2c2aca37800dc2f1f288debe4c164d3f15246` |
| `data-cs-v1/splits/cs_C1_foldb.npz` | `cbef511aa16a9a051e07a6a7ed8b0e081eefa7c0e18fb0143f80d0b321aa3d3b` |
| `data-cs-v1/splits/cs_C2_folda.npz` | `2d5c14bba9ee43da95d8a2cfd54bbb58e8c1cf04a95d153136ca5df616bc8072` |
| `data-cs-v1/splits/cs_C2_foldb.npz` | `b73be8eb5d8ff1750cae1e1437ad093dd23c31473ce53e834fc18719a97c693f` |
| `data-cs-v1/splits/cs_C3_folda.npz` | `a035a9ce70552c7f10ec20d4978c04cd8bbad620942868a4bde787d65cd932ce` |
| `data-cs-v1/splits/cs_C3_foldb.npz` | `fc7d69854b0ef483af7a7e23f0b3cc57c52bf3e1b304e92429a4f8176467f6c0` |
| `data-cs-v1/splits/splits_cs_v1.json` | `380d14de931a929852aa9d4961d2f738b7efcb0ee8345955c52f5a4b3d3c0f46` |

(方法 v1 从划分文件只读 meta_src / meta_tgt 的 pool_index 与 record、y_src、lab_src、y_tgt、part_tgt、known_labels、unknown_labels,不读波形 X。)

### 2.3 来源文件(不被执行,只记录来源)
| 文件 | sha256 | 说明 |
|---|---|---|
| `v32-cs/v32.py` | `762b2d3feebd0e161a98a912a4fe714674d5dd99e8984fa20a72991b37f42b98` | v3.2 实现;v33.py 的输入管线与它的第 1 节相同,但 v33/v34 **不 import** v32.py |
| `enc-cs-v1/enc.py` | `0d42df077b247809a52b87c520bbcda6837a483dc2ae840bf655c5e0cb025d99` | v33.load 由 enc.load_split 逐字复制而来(enc.py import torch,所以没有被 import) |

### 2.4 规格与运行记录
| 文件 | sha256 |
|---|---|
| `design-v3/addendum_v3_4.md` | `00647366b730133e1d7216b5329358a78224f9481066049a9698080ec2c0352d` |
| `v34-cs/decisions_prerun.md` | `86c64143f234bf7e2be47e4f02435dbf3cbcb73057abb89e2a328817ac88b5c0` |
| `v34-cs/summarize.py` | `79bdc9f780c0cb813d2a5bcc2e702b925a80cd4866cb71817f99345a79f61b7a` |
| `v34-cs/summary_v34_cs.json` | `7466206867644e4482c5dc3b0bf5b780be9cf9392d77f0f6b12a18277f8b13d6` |
| `v34-cs/summary_v34_cs.txt` | `4c28050b438d6ed59b29d74c74e1d2596be87e72a747ac94ecf1573f158c35c2` |
| `v34-cs/report.md` | `e377cd90f807c980bb400644b166099e4e18e5c958239119b517e029980b20e7` |
| `v34-cs/logs_run.txt` | `9855b2469e0266ec092a4eef0d8323a67cb008630ec68860ccee8e2bff071f8a` |

## 3. 方法 v1 的结果文件(用于比较;不重跑、不修改)

18 个运行结果 `v34-cs/runs/{划分}_s{种子}.json`,方法 v1 的数字取其中 `K10.OT.eval`:

| 文件 | sha256 |
|---|---|
| C1_folda_s0.json | `889f9458dd955be1e572cb7074d00f88f41a5cd72fb45510deb18c90a4b508f4` |
| C1_folda_s1.json | `ffd4d41c01fd6b76ad0ac72cf3f6ade477aeaf9a274c86fd0d30b6e03fda9c10` |
| C1_folda_s2.json | `ed77f511dc6456851d3a5401a98fed4c18b09a5c8c921e0df5e3d93fc7c5a39a` |
| C1_foldb_s0.json | `76b9b38687ea479b34d1b4840366316a676a1bad5339877b0665673a44b5b563` |
| C1_foldb_s1.json | `13b14f5e86eb05708602ab5cb7e856a5f5e65f0be7f4dd6321a508eed77c5e1a` |
| C1_foldb_s2.json | `91a2708dad9a784b9f497c3f588eadf4dd77c91b77a20b5f585d678a7d5111b0` |
| C2_folda_s0.json | `b6c5b5de6848645a4bc0739f818c61018d5e33ffd5d281becb63d01609f3277e` |
| C2_folda_s1.json | `c6f7e165f10695fc0d3e9f51f392545dc02e176445324584fa241ed5e240d504` |
| C2_folda_s2.json | `d473662876ee944a323024831519b12187892818254893942949d33a520ad31f` |
| C2_foldb_s0.json | `3ca33b47768ffe82009183b8b83eb5767c4048dc27e5339dc283c98a6a9e2295` |
| C2_foldb_s1.json | `265570f47fcaaa614f983deef7535ee8bca376fe0e5d4c8531ee9b771ad60b33` |
| C2_foldb_s2.json | `f2987e3e831d40ce38f04069afdff9b59bdb1ae6733e67aa33b81131a0d7a8c4` |
| C3_folda_s0.json | `5659403527159e79aa85252559d257d77025964f564d2a6fd1b308d0bb5f73e3` |
| C3_folda_s1.json | `ab51d41c42db208024a6f3440ceb16eadc5b54d074779e57a574c171a6afd328` |
| C3_folda_s2.json | `3581c72b3058b1d314ada58540541ef77caacda41aadbccd84f6f63db2a8c411` |
| C3_foldb_s0.json | `539bb576525a793e6dfff832b90e6e8052023596527da033f698dbb0f93251c3` |
| C3_foldb_s1.json | `a3557963f974aea8f3a52631fdebe963bca1b03ccd6c2f56ad93ef73f48813c4` |
| C3_foldb_s2.json | `3c6fb93f1fade26e5e89350274a8f3caa9c65c4a9e4fbcbef6e7eaf3bfcb5e2d` |

18 次运行的均值(T_eval,来自上述文件,已在 v34-cs/report.md 报告过):H 0.780,已知准确率 0.856,未知召回 0.749,未知聚类准确率 0.558,NMI 0.739;每划分 H(3 个种子平均)C1a 0.801、C1b 0.782、C2a 0.777、C2b 0.762、C3a 0.731、C3b 0.824。

**逐窗口预测的导出:** v34-cs/runs 里没有逐窗口预测。比较用的公共评估器需要逐窗口预测,所以在 cmp-cs-v1 中用**同一份 v34.py / v33.py(只读 import,不改动)**在同样的库版本下重新计算 K = 10 的 OT,把 T_eval 每个窗口的最终类别导出到 `cmp-cs-v1/method_v1_preds/`,并核对导出预测经公共评估器得到的 5 个指标与上表 json 中的 `K10.OT.eval` **逐项完全相同**(差值 0)。这是导出,不是重跑方法得到新结果;若不完全相同,如实报告,并仍以 json 中的数字为方法 v1 的结果。

## 4. 冻结声明

从本文件写定起,**方法 v1 不再修改**:不改代码、阈值、种子、K、特征、合并规则,也不根据任何基线结果调整。上面列出的文件若有任何字节变化,比较即作废,需另立新版本并如实说明。
