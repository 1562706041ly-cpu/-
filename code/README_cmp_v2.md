# cmp-cs-v2：四个常用基线（OSBP、DANN+阈值、DCC、PLA-CLM）的运行说明

**目的：** 在 100 % → 50 % 的 6 个跨转速划分上，用你的 GPU 跑四个基线，并把每个 T_eval 窗口的预测发回给我。
- 规模：4 个方法 × 6 个划分 × 种子 0、1、2，共 72 个运行。
- **你的电脑上不计算任何指标。** 指标由我在沙箱里计算，用的是和方法 v1、v2 同一个评估器。
- 登记文件是 `register_cmp_v2.md`，在本文件夹的上一级。
- 不用 75 % 数据，也不要把它放进来。

**和 cmp_v1 的区别：**
- 数据**沿用 cmp_v1 已经合并好的 `D:\DCWRU_Data\cmp_cs_v1\splits_f16`**，不用重新下载或合并。
- 只需要下载本代码分支。

所有命令都在 **Windows PowerShell 5.1** 里运行（开始菜单里的"Windows PowerShell"）。默认路径：
- Python：`D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe`。所有脚本都可以用 `-PY <路径>` 改。
- 数据：`D:\DCWRU_Data\cmp_cs_v1\splits_f16`。所有脚本都可以用 `-Data <文件夹>` 改。

## 0. 一共 4 步
| 步骤 | 做什么 | 时间 |
|---|---|---|
| 1 | 下载代码 ZIP，解压，找到内层的 `code` 文件夹 | 几分钟 |
| 2 | `run_check_cmp2.ps1`：核对代码和数据的哈希，检查 GPU，四个方法各跑 40 步 | 约 3–5 分钟 |
| 3 | `run_cmp2.ps1`：72 个正式运行，可以分几次跑 | OSBP + DANN + DCC 约 3.5–6 小时；PLA-CLM 约 6–18 小时（见第 5 节） |
| 4 | `collect_cmp2.ps1`：收集小文件并上传 | 1 分钟 |

## 1. 下载与解压
1. 在 GitHub 上打开我告诉你的**代码分支**，点 `Code` → `Download ZIP`。
2. 右键 → 全部解压缩，解压到 `D:\chuqishiyan1\cmp_cs_v2_code`。
3. 找到真正的代码文件夹：
   ```powershell
   Get-ChildItem -Path D:\chuqishiyan1\cmp_cs_v2_code -Recurse -Filter run_cmp2.ps1 | Select-Object -ExpandProperty DirectoryName
   ```
   - 输出的文件夹以 `\code` 结尾，下文叫"代码文件夹"。命令里的 `<代码文件夹>` 都换成这个路径；路径里有空格时，加英文双引号。
   - 应该只输出一个路径。输出多个说明解压了两次，删掉多余的一份。
4. 确认数据还在：
   ```powershell
   Get-ChildItem D:\DCWRU_Data\cmp_cs_v1\splits_f16
   ```
   - 应该列出 6 个 `cs_..._f16.npz`，每个约 70 MB。
   - 如果文件已经删了，告诉我，我把 cmp_v1 的数据分支再发一次。

## 2. 检查（必须先通过）
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\run_check_cmp2.ps1
```
脚本依次做下面几件事：
1. 核对代码：通过时显示 `code manifest OK (NN files)`。出现 `STOP:` 说明有文件被改过或缺失。
2. 核对数据：显示 6 行 `data OK cs_..._f16.npz`，约需 1 分钟。
3. 打印 torch、CUDA、numpy、scipy、scikit-learn 的版本和显卡名（应为 RTX 2060）。
4. 四个方法在 C1_folda、种子 0 上各跑 40 步（GPU）：
   - 每个方法显示 `===== SMOKE_..._C1_folda_s0 =====`，完成后显示 `done ... in N s`；
   - 日志在 `runs_check2\log_SMOKE_*.txt`；
   - 这些短运行的结果没有意义。
5. 全部通过时，显示绿色的 `CHECK PASS: check_PASS_cmp2.txt written. Smoke seconds: osbp=.. dann=.. dcc=.. placlm=..`。**请把这一行发给我**，我用它更新运行时间的估计。

失败时会显示红色的 `SMOKE FAIL`、`CHECK FAILED` 或 `STOP`。这时把整个 `runs_check2` 文件夹和窗口截图发给我，不要开始第 3 步。

**检查通过以后，不要修改本文件夹里的任何文件**（包括本 README）。任何一个字节变了，`run_cmp2.ps1` 都会拒绝运行。

## 3. 正式运行
建议分三次跑：先跑三个快的方法，再分种子跑 PLA-CLM。
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\run_cmp2.ps1 -Methods "osbp,dann,dcc"
powershell -ExecutionPolicy Bypass -File .\run_cmp2.ps1 -Methods "placlm" -Seeds "0"
powershell -ExecutionPolicy Bypass -File .\run_cmp2.ps1 -Methods "placlm" -Seeds "1,2"
```

**参数：**
- 不加参数时跑全部 72 个运行。顺序是 OSBP、DANN、DCC、PLA-CLM，每个方法内先跑种子 0 的 6 个划分，再跑种子 1、2。
- 用 `-Splits "C1_folda,C1_foldb"` 可以只跑部分划分。
- 参数值请用英文双引号括起来，用逗号分隔，不要加空格。

**运行时：**
- 启动时会再核对一次代码、`check_PASS_cmp2.txt` 和数据。
- 屏幕上每个运行显示一段：开始是 `[3/72] start CMP2_OSBP_C2_folda_s0 at 14:03:11`，结束是绿色的 `done CMP2_OSBP_C2_folda_s0 in 280 s`。
- 结果写在 `runs_cmp2\<标签>\pred_cmp.npz` 和 `run_info.json`，日志写在 `log_<标签>.txt`。

**看进度：** 另开一个 PowerShell 窗口，运行：
```powershell
cd <代码文件夹>
Get-ChildItem log_CMP2_*.txt | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content -Wait -Tail 5
```
各方法写日志的频率不同：
- OSBP、DANN：每 1000 步写一行 `step 3000/10000 loss=... (123s)`，括号里是已用的秒数。
- DCC：每 500 步写一行；从第 400 步起，每 200 步还会写一行 `[cluster]`。
- PLA-CLM：每 500 步写一行。

**停止与续跑：**
- 随时可以按 Ctrl+C。再运行同一个命令时，已完成的运行会显示 `skip (done)`。
- 被打断的那一个运行没有输出文件，下次会从头重跑。请把它的标签告诉我，我记进报告。

**失败：**
- 运行异常退出、日志出现 nan 或 inf、输出检查失败时，会显示红色的 `FAILED`、`NON-FINITE` 或 `OUTPUT CHECK FAILED`。这个运行会记入 `invalid_runs_cmp_v2.csv`，批处理继续跑下一个。
- **不要自己重跑，也不要因为结果看起来差就重跑或删除任何文件。** 把 `invalid_runs_cmp_v2.csv` 和对应的日志发给我。
- 我确认是环境问题后，才会让你用 `-RetryTags "标签"` 重跑一次。

**同时运行其他程序：**
- **不要同时开两个 GPU 任务**，包括 OSCL 或其他训练。上次 MFCL 就因为和 OSCL 同时跑，从约 44 分钟变成了约 100 分钟。
- 不跑 GPU 任务时，可以正常用电脑。脚本把 CPU 线程限制为 2，把进程优先级设为 BelowNormal。

## 4. 收集与上传
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\collect_cmp2.ps1
```
1. 脚本会生成文件夹 `upload_cmp_v2` 和压缩包 `upload_cmp_v2.zip`，并显示 `collected N of 72 runs` 和缺少的标签。
   - 包里只有预测文件、run_info、日志、检查文件、无效运行列表和代码清单，预计几 MB。
2. 上传步骤：
   1. 在 GitHub 网页上打开我指定的**结果分支** `results-cmp-v2`。
   2. 点 `Add file` → `Upload files`。
   3. 把 `upload_cmp_v2.zip` 拖进去。
   4. 点 `Commit changes`。
3. 可以中途先上传一部分，例如 OSBP、DANN、DCC 跑完后先传一次，最后再传完整的一份。

## 5. 预计时间与估计方法
| 方法 | 每个运行 | 18 个运行 | 依据 |
|---|---|---|---|
| OSBP | 约 4–7 分钟 | 约 1.2–2 小时 | 沙箱 CPU 上每步 0.04 s，10000 步约 400 s，再换算到 GPU（见下） |
| DANN | 约 5–8 分钟 | 约 1.5–2.5 小时 | 沙箱 CPU 上每步 0.05 s，10000 步约 500 s |
| DCC | 约 3–4 分钟 | 约 1–1.2 小时 | 沙箱 CPU 上一次完整的 3000 步运行用了 224 s，包括 14 次 k-means 聚类（聚类在 CPU 上算，GPU 不能加速这一部分） |
| PLA-CLM | 约 20–60 分钟 | 约 6–18 小时 | 沙箱 CPU 上每步 2.55 s（ResNet-10，128 + 128 个窗口），10000 步，再换算到 GPU（见下） |

**怎么换算：**
- **OSBP、DANN、DCC 用的小编码器和 OVANet 相同。** 上次 OVANet 1500 步，沙箱 CPU 用 125 s，你的 GPU 用 77 s，比例约 0.6。小网络的时间主要花在数据增强和调度上，GPU 加速不多。
- **PLA-CLM 是大卷积网络，和 MFCL 相近。** 上次 MFCL 沙箱 CPU 每次迭代 1.67 s，你的 GPU 约 0.105 s，比例约 0.063。按这个比例，PLA-CLM 每步约 0.16 s，10000 步约 27 分钟。这类换算的不确定性大，所以写成 20–60 分钟。

**怎么核实：**
- 第 2 步最后一行的 `Smoke seconds` 只作参考，因为里面包括启动和推断的时间。
- 第一个 PLA-CLM 正式运行开始后，看日志里 `step 500/10000 ... (N s)` 这一行，整次运行约需 N × 20 秒。也可以把这一行发给我，我帮你算。
- 每个运行结束时屏幕上的 `done ... in N s`，以及 `run_info.json` 里的 `seconds`，就是实际秒数。
- 如果 PLA-CLM 每次超过 90 分钟（18 次超过 27 小时），而你不能接受，先停下来告诉我。改批大小或步数属于偏离登记，需要我先另写登记再跑，你不要自己改。

## 6. 文件
| 文件 | 用途 |
|---|---|
| `run_check_cmp2.ps1`、`run_cmp2.ps1`、`collect_cmp2.ps1`、`cmp2_common.ps1` | 第 2–4 步 |
| `cmp_run2.py` | 一个运行（方法 × 划分 × 种子）→ `runs_cmp2\<标签>\pred_cmp.npz` |
| `baselines_cmp2.py` | OSBP、DANN+阈值、DCC 的移植 |
| `placlm_port.py` | PLA-CLM 的复现（论文没有公开代码） |
| `cs_adapter.py`、`da_common.py`、`etf_da.py`、`kr_modules.py`、`gpu_runtime.py`、`check_pred.py` | 从 cmp_v1 原样拷贝，sha256 与 cmp_v1 相同 |
| `code_manifest_cmp_v2.json`、`data_sha256_cmp_v2.json` | 代码与数据的 sha256 |

## 7. 规矩（与以前相同）
1. 检查通过后不改任何文件。
2. 不因为结果低而重跑、删除或挑选运行。低 H、全部判为已知、全部判为未知，都是有效运行。
3. 只有技术失败才算无效，由脚本记录。环境性中断请告诉我。
4. 结果（预测文件）只发给我。
