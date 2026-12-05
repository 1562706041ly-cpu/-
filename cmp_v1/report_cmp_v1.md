# cmp-cs-v1 报告:方法 v1 冻结、比较登记、基线代码与数据交付(沙箱部分)

日期 2026-12-05(UTC)。本报告只记录沙箱里做了什么;**没有任何基线结果**(基线在用户 GPU 上运行,结果尚未产生)。没有 push。没有读 raw-bruinsma、/tmp/access_token 或任何 75 % 数据。

## 1. 时间顺序(事实)
| 时间(UTC) | 事件 |
|---|---|
| 15:05 | 写定 `freeze_method_v1.md`(方法 v1 = v3.4 OT,K = 10;40 个文件的 sha256) |
| 15:05–15:15 | 写基线代码;只在**合成随机数据**(与 cs 划分同形状)上跑 40 步冒烟和计时 |
| 15:16 | 写定 `register_cmp_v1.md` |
| 15:17 之后 | 方法 v1 逐窗口预测导出与评估器核对;float16 检查;真实数据 40 步冒烟;CPU 计时;计算下界 v1-noTA;PowerShell 脚本测试;冻结代码清单 |

真实数据上的基线运行(冒烟和计时)都在两份文档写定之后,且**没有计算或查看任何基线指标**:冒烟只看 `check_pred.py` 的格式检查;计时运行只保留秒数行,预测文件和完整日志随即删除。

## 2. 文件
| 路径 | 内容 |
|---|---|
| `freeze_method_v1.md` | 方法 v1 冻结文件 |
| `register_cmp_v1.md` | 比较登记 |
| `e0p_patch.diff` | `m2_paderborn_kr.py` → `m2_paderborn_kr_cmp.py` 的全部差异(3 处) |
| `code/` | 交给用户的代码(解压后直接用),说明 `code/README_cmp_v1.md` |
| `data_delivery/` | 6 个划分的 float16 分卷(12 个,每个 ≤ 41,943,040 字节)、`parts_sha256_cmp_v1.json`、`merge_cmp_v1.py` |
| `sandbox_tools/` | 沙箱用:评估器 `evaluate_cmp.py`、比较 `compare_cmp.py`、方法 v1 导出与下界 `v1_export.py`、单元测试 `test_cmp.py`、合成数据 `make_synth.py`、计时 `time_cpu.sh`、清单 `make_manifest.py` |
| `method_v1_preds/` | 方法 v1(OT,K = 10)18 个运行的 T_eval 逐窗口预测(`pred_cmp.npz`)+ `eval_rows.json` |
| `lb_preds/` | 下界 v1-noTA 的 18 个预测 + `eval_rows.json` |
| `compare_cmp_v1_lb_only.txt/.json` | 方法 v1 − v1-noTA 的比较 |
| `tests_cmp_v1.json` | 单元测试结果与 float16 误差 |
| `SHA256SUMS_cmp_v1.txt` | 本文件夹全部文件的 sha256 |

### 代码清单(`code/code_manifest_cmp_v1.json`,sha256 `7034fb9dd92321016c67bc8165d43020b224b0759affcfe32e7820c965bdcf08`)
| 文件 | sha256 | 来源 |
|---|---|---|
| baselines_da1.py | `9c049f95ce15b619077fe308a4bdc2d344427cf7c5d81e217f55411046df9896` | code-da-v2-1,原样 |
| etf_da.py | `cb4c644baaf3fadacc093e9597c3ba77d5a860923aabb4f02d4c4c7154e25332` | code-da-v2-1,原样 |
| da_common.py | `f04306b97e2929495916669f32f538e3cc9617775e0ae1bee6817bee2b458138` | code-da-v2-1,原样 |
| kr_modules.py | `7dfe0e59aed59963b03386fd78a0d00ef4966d2d776d6846112385f1b88a303f` | code-da-v1/v2-1,原样 |
| gpu_runtime.py | `ea887065b94e6c07692121bbd249012d36b808ebc914283050afc9d52d075046` | code-da-v1/v2-1,原样 |
| m2_paderborn_kr_cmp.py | `44cd3cedc2fcf757d3d919bc8618368d538fba264d5d5a8f88965404e6187b20` | 原 `e86d3c0e…` + 3 处改动 |
| mfcl_sequence_aug.py | `c1c1fc0fb5ee2fd53fbee56f7340a12879fb47648c1237e446cd93b31e6b3add` | MFCL 官方 datasets/sequence_aug.py,原样 |
| mfcl_port.py | `d784dc185f7b8420b3ec01d00b68930b8e44dd5839eb69f5adfb5286a5721bc5` | 新(MFCL 移植) |
| cs_adapter.py | `adf8d649967a0cc63de0d533c62680f69b0f8f220fbe80e0049c6b6215ced912` | 新 |
| cmp_run.py | `60bc0ed9de7c83ebf01fb91e828e3f182a1663a0e76ca51c825f60398773d093` | 新 |
| check_pred.py | `9e17269976a86ae84b461c6676770b8817b837d9e586e6d86fbb41077483caab` | 新 |
| cmp_common.ps1 | `1fe4c485676f8fd8850f1948c06bca05321a92cdc7b880fa467f53084171fcbf` | 新 |
| run_check_cmp.ps1 | `f3a51af5412eef46e0023594d4d00f770e4882e6466974a52a0df8f70ac0dcb6` | 新 |
| run_cmp.ps1 | `0e1562b43f89eb9ffc29f3edd3a0168ced3ba35bcb8efc0bf9e81d1a33773f16` | 新 |
| collect_cmp.ps1 | `67f9a9c090125eae3dfc20980cadac4e19023d289a78aadea85f26f940d45de4` | 新 |
| data_sha256_cmp_v1.json | `744e365a5e5c4d58334305b196d6142e2a28a77c8d002a0be821f237e987cab8` | 合并后 6 个数据文件的 sha256 |
| README_cmp_v1.md | `3a379860964f1b0879e88e608249906d45fc35f5751456423a36d9f4996510bd` | 新 |

代码只用 torch、numpy、scipy、scikit-learn 和标准库(与 code-da-v2-1 相同;MFCL 官方代码里的 timm、tqdm、pandas、prettytable、torchvision 都没有用)。

## 3. 检查结果(事实)
- **评估器复现方法 v1**:用冻结的 v34.py / v33.py(只读 import)导出 K = 10 OT 的逐窗口预测,经公共评估器(直接调用 `v34.evaluate_g`)得到的 5 个指标与 `v34-cs/runs/*.json` 的 `K10.OT.eval` **18/18 完全相同(差值 0)**,未知类别数也全部相同。均值:H 0.780,已知准确率 0.856,未知召回 0.749,未知聚类准确率 0.558,NMI 0.739。
- 冻结文件里的 41 个 sha256 在工作结束时重新核对,全部与现有文件一致;v33-cs / v34-cs 中没有写入任何文件。
- 单元测试 `test_cmp.py`:45/45 通过(6 个划分的读取、float16 副本的非 X 数组与原文件逐元素相同、T_eval 顺序与评估器一致、E0′ 格式、OVANet 数据包、评估器的已知答案用例、与 `v33.evaluate` 一致、自助法与 v34-cs `summarize.boot` 相同)。
- E0′ 补丁:不加新参数时,补丁版与原 `m2_paderborn_kr.py` 在同一输入(C1_folda,种子 1,40 步,CPU)上 `raw_V`、`raw_U`、有标签集合逐元素相同,日志除时间外相同;加 `--lab-key` 时有标签集合 = `lab_src`(96 个)。
- 真实数据 40 步冒烟(CPU,C1_folda,种子 0):三个方法都正常结束,输出通过格式检查(869 个 T_eval 预测)。
- PowerShell:沙箱装了 PowerShell 7.4.6(Linux),用一个把 CUDA 换成 CPU 的包装脚本测试了 `run_check_cmp.ps1`(真实数据)、`run_cmp.ps1`(合成数据:完成、续跑跳过、注入失败记入 csv 后继续、失败不自动重跑、`-RetryTags`、代码改动后门控拒绝)、`collect_cmp.ps1`。测试中发现并修正了一个错误(公共脚本的 `$script:SPLITS` 与参数 `$Splits` 同名,PowerShell 变量不区分大小写)。**没有在 Windows PowerShell 5.1 上运行过**;5 个 .ps1 都是纯 ASCII,写法沿用已在你电脑上验证过的 da2_common.ps1。

## 4. float16 对基线输入的影响(6 个划分,源域 + 目标域全部窗口;谱和 0-1 输入取每个文件均匀分布的 600 个窗口)
| 量 | 最大值(6 个划分中) |
|---|---|
| 原始幅值最大绝对差 | 0.0075 g(数据最大幅值约 22 g) |
| 窗口标准化后(E0′、OVANet 的波形输入)最大绝对差 | 0.0064(单位:窗口标准差) |
| 对数谱(E0′、OVANet 编码器内部)绝对差:中位数 / 99.9 % 分位 / 最大 | 0.0004 / 0.073 / 3.7 |
| 对数谱误差按每个频点的标准差计:99.9 % 分位 / 最大 | 0.076 / 2.97 |
| MFCL 0-1 归一化输入最大绝对差 | 0.0005 |

对数谱的大误差只出现在幅值接近 0 的个别频点(谱谷和奈奎斯特频点,对数把极小幅值的相对误差放大):C3_folda 的 246 万个值中只有 183 个(0.007 %)误差超过 0.3。我判断这不会实质改变三个基线的输入;方法 v1 用 float32 原文件预先算好的特征,不受影响。

## 5. 下界 v1-noTA(登记第 6 节,在两份文档写定后计算)
| | H | 已知准确率 | 未知召回 | 未知聚类准确率 | NMI |
|---|---|---|---|---|---|
| 方法 v1 | 0.780 | 0.856 | 0.749 | 0.558 | 0.739 |
| v1-noTA | 0.617 | 0.709 | 0.608 | 0.516 | 0.633 |

方法 v1 − v1-noTA:H +0.163 [+0.073, +0.254](18 对中 13 对更高、5 对更低;每划分 +0.325、+0.327、+0.103、+0.033、+0.071、+0.115),按登记写法"方法 v1 优于 v1-noTA";未知聚类准确率 +0.042 [−0.024, +0.129],"未见差异"。这说明目标域统计量对齐这一步对 H 有作用。注意这是开发数据上的比较(方法 v1 的 K = 10 是看过结果后选的)。

## 6. 偏离与改动(全部写在登记第 2、3 节)
1. **所有方法用同一个有标签集合 `lab_src`**。E0′ 与 OVANet 原来在程序内按每类 10 %、按安装均分自行抽标签:C1 的数量相同(48 / 48),C2、C3 原规则给 48 / 32,`lab_src` 是 40 / 40。原抽样仍然执行,随机数流不变。
2. E0′:`m2_paderborn_kr_cmp.py` 改了 3 处(`--lab-key`、`--save-feat-all` 两个参数,特征文件名带种子号)。不写 val_* 元数据,因为 cs 划分中源域与目标域窗口数相同,原脚本按长度区分元数据时会把 val_* 当成 train 元数据。结果是 T_adapt 行的安装名为 'NA',保持了 da-v1 中"目标窗口与源域窗口不同安装"的屏蔽语义。
3. OVANet:代码一字未改,只在运行时替换 `balanced_labels` 的返回值。
4. MFCL:见第 7 节。
5. 只拒识方法(OVANet、MFCL)的未知类聚类用 k = 3,**等于真实未知类数,这是基线的优势**;E0′ 的原生输出同样用了 3 个未知中心。
6. 数据:float16 副本(第 4 节)。

## 7. MFCL 复现程度
- 来源:官方仓库 `ChnGuiping/MFCL`,提交 `e94a39240b5794d4756b72e7451953eea5419c83`(2026-05-30)。我在沙箱里克隆过,与 `.work/code` 的 7 个文件逐字节相同;克隆已删除,`mfcl_sequence_aug.py` 是其中 `datasets/sequence_aug.py` 的原样副本。仓库里我没有看到许可证文件,复制的代码只供本论文对比使用。
- **保留的部分**:LeNet-1D 主干、256 维瓶颈、3 类头(2 个已知类 + 未知)、域判别器(1024 隐层,BN,Sigmoid);6 个损失 L_sce、L_adv(DANN + WarmStart GRL)、L_prt、L_tcl(SupCon 温度 0.3)、L_sal(GRL 在特征与分类头之间)、L_ucl(目标原型修正伪标签,已知 / 未知分组);总损失权重;官方增强(0-1 归一化;噪声、遮挡、增益、平移、翻转、衰落);SGD 及参数组学习率、LambdaLR;批 32;50 个 epoch × 500 次迭代,前 6 个 epoch 热身。官方代码中与论文不一致的写法照样保留(以代码为准,见登记 3.3)。
- **改动的部分**:输入通道 1 → 4(唯一结构改动);源域数据流只用 `lab_src` 窗口,目标数据流用 T_adapt,其余无标签源域窗口不用;不做每个 epoch 的目标测试集验证,不选最好 epoch,取最后的模型;固定种子;cudnn 确定性;用进程内的打乱批迭代器替换 DataLoader(无工作进程);不计算源域强视图(从未使用)。
- **不能复现的部分**:官方训练加载器的参数(数据读取文件不完整),shuffle = True、drop_last = True 是假设;论文表中的数字是最后 epoch 还是最好 epoch 无法确定。
- 需要注意:有标签源域只有 80–96 个窗口,25000 次迭代 × 批 32 相当于每个有标签窗口被看约 8000–10000 次,远多于论文设定(每类 320 个训练样本)。这是"默认超参数"在本数据上的后果,按登记不调整。

## 8. 运行时间
沙箱 CPU 实测(2 线程,C1_folda,种子 0,完整长度,不看指标):E0′ 285 s;OVANet 125 s;MFCL 没有跑完整的 25000 次迭代(按 CPU 速度约 10.7 小时,超过沙箱单次命令时限),改为按真实调度测了 200 次热身迭代和 200 次主阶段迭代:0.64 s / 次和 1.67 s / 次,外推整次约 38,700 s。

用户 GPU 上的估计(推导写在 README 第 6 节):
| 方法 | 每个运行 | 18 个运行 |
|---|---|---|
| E0′ | 40–70 s | 12–21 分钟 |
| OVANet | 25–45 s | 8–14 分钟 |
| MFCL | 30–90 分钟 | 9–27 小时 |
| 合计 | | 约 10–28 小时,其中 MFCL 占绝大部分 |

MFCL 的估计不确定性大(按计算量约 30 分钟,按 E0′ 的 CPU / GPU 比例换算约 1.5–2.7 小时)。README 告诉用户怎样从第一个 MFCL 运行日志中 step 3000 和 step 3500 两行的秒数推算整次时间,也写明 MFCL 每次超过 2 小时时先停下告诉我:缩短迭代次数要先另写登记。

## 9. 用户需要知道的事
1. 先 `merge_cmp_v1.py`(得到 `RESULT: ALL OK`),再 `run_check_cmp.ps1`(得到 `CHECK PASS`),再 `run_cmp.ps1`;建议先 `-Methods "e0p,ovanet"`(约半小时),MFCL 再按种子分几晚跑。
2. 解压后的内层文件夹用 `Get-ChildItem -Recurse -Filter run_cmp.ps1`、`-Filter merge_cmp_v1.py` 查找;脚本必须在自己所在的文件夹里运行(脚本会自动 `Set-Location` 到自己的位置)。
3. 代码分支与数据分支要分开下载:代码在 `cmp-cs-v1/code/`,数据在 `cmp-cs-v1/data_delivery/`(约 418 MB 分卷)。README 里分支名留给推送时告知。
4. 失败不自动重跑;被 Ctrl+C 或断电打断的运行会从头重跑,请告知标签。
5. 发回 `collect_cmp.ps1` 生成的 `upload_cmp_v1.zip`(预计几 MB)。之后我在沙箱里运行 `sandbox_tools/compare_cmp.py --runs <解压目录>/runs_cmp` 得到登记第 7 节的全部比较。
6. 结论必须同时写明两个方向相反的偏差:方法 v1 的 K = 10 是看过开发结果后选的;基线得到了真实未知类数 k = 3。

## 10. 未完成 / 限制
- 没有在 GPU 和 Windows PowerShell 5.1 上运行过任何东西(沙箱没有);第一次运行请看检查脚本的输出。
- MFCL 的 CPU 完整长度运行没有跑完(见第 8 节),只按两个阶段的实测速度外推。
- 用户 GPU 上 E0′ / OVANet 的时间是由以前实测的 E0、TRAILER 时间推算的,不是本代码的实测。
- 沙箱里装的 PowerShell 7.4.6 和用来测试的 torch / scikit-learn(`pk`)已删除;真实数据的合并测试文件(`merged_test`)和所有冒烟、计时输出也已删除。
