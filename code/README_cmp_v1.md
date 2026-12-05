# cmp-cs-v1:三个基线(E0′、OVANet、MFCL)在跨转速划分上的运行说明

目的:在 100 % → 50 % 的 6 个跨转速划分上,用你的 GPU 跑三个基线(3 方法 × 6 划分 × 种子 0、1、2 = 54 个运行),把每个 T_eval 窗口的预测发回给我。**你的电脑上不计算任何指标**,指标由我在沙箱里用同一个评估器计算(与方法 v1 的数字用同一函数)。登记文件是 `register_cmp_v1.md`,方法 v1 的冻结文件是 `freeze_method_v1.md`(都在本文件夹的上一级)。75 % 数据不用,也不要放进来。

所有命令都在 **Windows PowerShell 5.1** 里运行(开始菜单里的"Windows PowerShell")。默认路径:
- Python:`D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe`(所有脚本可用 `-PY <路径>` 改)
- 合并后的数据:`D:\DCWRU_Data\cmp_cs_v1\splits_f16`(所有脚本可用 `-Data <文件夹>` 改)

## 0. 一共 5 步
| 步骤 | 做什么 | 时间 |
|---|---|---|
| 1 | 下载代码 ZIP 和数据 ZIP,解压,找到内层文件夹 | 几分钟 |
| 2 | 合并数据分卷并核对 sha256 | 约 1–2 分钟 |
| 3 | `run_check_cmp.ps1`:代码和数据哈希、GPU、三个方法各 40 步 | 约 3–5 分钟 |
| 4 | `run_cmp.ps1`:54 个运行(可分几次跑) | E0′ + OVANet 约 25–40 分钟;MFCL 约 9–27 小时(见第 6 节) |
| 5 | `collect_cmp.ps1`:收集小文件并上传 | 1 分钟 |

## 1. 下载与解压
1. 在 GitHub 上分别打开**代码所在的分支**和**数据所在的分支**(我推送后会告诉你分支名),点 `Code` → `Download ZIP`。
2. 解压(右键 → 全部解压缩):
   - 代码 ZIP 解压到 `D:\chuqishiyan1\cmp_cs_v1_code`
   - 数据 ZIP 解压到 `D:\DCWRU_Data\cmp_cs_v1_dl`
3. GitHub 的 ZIP 解压后会多出一层或几层同名文件夹(例如 `...\cmp_cs_v1_code\仓库名-分支名\仓库名-分支名\...`)。用下面的命令找到真正的位置(逐行运行):
   ```powershell
   Get-ChildItem -Path D:\chuqishiyan1\cmp_cs_v1_code -Recurse -Filter run_cmp.ps1 | Select-Object -ExpandProperty DirectoryName
   Get-ChildItem -Path D:\DCWRU_Data\cmp_cs_v1_dl -Recurse -Filter merge_cmp_v1.py | Select-Object -ExpandProperty DirectoryName
   ```
   第一行输出的文件夹(以 `\code` 结尾)叫"代码文件夹",第二行输出的(以 `\data_delivery` 结尾)叫"数据文件夹"。每行应该只输出一个路径;如果输出多个,说明解压了两次,删掉多余的一份。下面的命令里把 `<代码文件夹>`、`<数据文件夹>` 换成这两个路径(路径里有空格时加英文双引号)。

## 2. 合并数据(需要约 0.9 GB 空闲空间)
```powershell
cd <数据文件夹>
& D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe merge_cmp_v1.py --dest D:\DCWRU_Data\cmp_cs_v1\splits_f16
```
预期输出:6 行 `OK cs_..._f16.npz <sha256>`,6 行 `ok X_src (2240, 4, 2048) float16 ...`(C3 是 2080),最后一行 `RESULT: ALL OK`。出现 `FAIL` 时把整个窗口的输出截图发给我,不要继续。合并后的 6 个文件(每个约 70 MB)的 sha256 也记在代码文件夹的 `data_sha256_cmp_v1.json` 里,第 3、4 步每次启动都会再核对一次。合并成功后数据 ZIP 和 `cmp_cs_v1_dl` 文件夹可以删掉。

## 3. 检查(必须先通过)
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\run_check_cmp.ps1
```
脚本依次:
1. `code manifest OK (NN files)`:核对本文件夹每个代码文件的 sha256(`code_manifest_cmp_v1.json`)。出现 `STOP:` 说明文件被改过或缺失。
2. 6 行 `data OK cs_..._f16.npz`(约 1 分钟)。
3. 打印 torch / CUDA / numpy / scipy / scikit-learn 版本和显卡名(应为 RTX 2060)。
4. 三个方法在 C1_folda、种子 0 上各跑 40 步(GPU),每个显示 `===== SMOKE_..._C1_folda_s0 =====`,完成后 `done ... in N s`。日志在 `runs_check\log_SMOKE_*.txt`。这些短运行的结果没有意义。
5. 全部通过时显示绿色 `CHECK PASS: check_PASS_cmp.txt written. Smoke seconds: e0p=.. ovanet=.. mfcl=..`。

失败时(红色 `SMOKE FAIL` / `CHECK FAILED` / `STOP`):把整个 `runs_check` 文件夹和窗口截图发给我,不要开始第 4 步。

**通过之后不要修改本文件夹里的任何文件**(包括本 README)。任何一个字节变了,`run_cmp.ps1` 都会拒绝运行。

## 4. 正式运行
建议分两次:先跑两个快的方法,再跑 MFCL。
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\run_cmp.ps1 -Methods "e0p,ovanet"
powershell -ExecutionPolicy Bypass -File .\run_cmp.ps1 -Methods "mfcl"
```
- 不加参数时跑全部 54 个(顺序:E0′ 18 个,OVANet 18 个,MFCL 18 个;每个方法内先种子 0 的 6 个划分,再种子 1、2)。MFCL 很慢,可以按种子分几晚跑:`-Methods "mfcl" -Seeds "0"`,下一次 `-Seeds "1"`,再 `-Seeds "2"`。也可以用 `-Splits "C1_folda,C1_foldb"` 只跑部分划分。参数值请用英文双引号,逗号分隔,不要有空格。
- 启动时再核对代码、`check_PASS_cmp.txt` 和数据。
- 屏幕上每个运行一段:`[3/54] start CMP_E0P_C2_folda_s0 at 14:03:11`,`===== CMP_E0P_C2_folda_s0 =====`,结束时绿色 `done CMP_E0P_C2_folda_s0 in 52 s`(这就是该运行的秒数)。结果在 `runs_cmp\<标签>\pred_cmp.npz` 和 `run_info.json`(里面也有 `seconds`),日志 `log_<标签>.txt`。
- **看进度**:另开一个 PowerShell 窗口:
  ```powershell
  cd <代码文件夹>
  Get-ChildItem log_CMP_*.txt | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content -Wait -Tail 5
  ```
  MFCL 每 500 次迭代写一行 `epoch 7/50 step 3500/25000 loss=... (1234s)`,括号里是到这一步为止的秒数。日志是 UTF-16 编码(Windows PowerShell 5.1 的 `*>` 重定向),`Get-Content` 能正常显示;发回时不用转换。
- **停止与续跑**:随时可以按 Ctrl+C。再运行同一个命令,已完成的运行显示 `skip (done)`。被 Ctrl+C 或断电打断的那一个运行没有输出文件,会从头重跑(MFCL 一次最多损失约 1 小时)。请把被打断的标签告诉我,我记进报告。
- **失败**:某个运行异常退出、日志里出现 nan / inf、或输出检查失败时,显示红色 `FAILED` / `NON-FINITE` / `OUTPUT CHECK FAILED`,记入 `invalid_runs_cmp_v1.csv`,批处理继续下一个。失败过的运行下次不会自动重跑(显示 `skip (failed before ...)`)。**不要自己重跑,也不要因为结果看起来差而重跑或删除任何文件**;把 `invalid_runs_cmp_v1.csv` 和对应日志发给我。我确认是环境问题后,才会让你用 `-RetryTags "标签"` 重跑一次。
- 不要同时开两个批处理(同一块 6 GB 显卡)。运行时可以正常用电脑;脚本把 CPU 线程限制为 2、进程优先级设为 BelowNormal,没有 DataLoader 工作进程。

## 5. 收集与上传
```powershell
cd <代码文件夹>
powershell -ExecutionPolicy Bypass -File .\collect_cmp.ps1
```
生成文件夹 `upload_cmp_v1` 和压缩包 `upload_cmp_v1.zip`(只含预测文件、run_info、日志、`check_PASS_cmp.txt`、`invalid_runs_cmp_v1.csv`、代码清单,预计几 MB,每个文件远小于 25 MB),并显示 `collected N of 54 runs` 和缺少的标签。

上传:在 GitHub 网页上进入我告诉你的结果分支 → `Add file` → `Upload files` → 把 `upload_cmp_v1.zip` 拖进去 → `Commit changes`。如果压缩包 ≥ 25 MB(脚本会提示),改为把 `upload_cmp_v1` 文件夹里的内容拖进去。也可以中途先上传一部分(例如 E0′ + OVANet 跑完后),最后再上传完整的一份。

## 6. 预计时间与估计方法
| 方法 | 每个运行 | 18 个运行 | 依据 |
|---|---|---|---|
| E0′ | 约 40–70 s | 约 12–21 分钟 | 你的电脑上 Bg4 / E0 的 2100 步运行实测 30–50 s;cs 划分的无标签窗口约多 1.8 倍(k-means、K/R 刷新、特征提取随窗口数增加),所以上调 |
| OVANet | 约 25–45 s | 约 8–14 分钟 | 你的电脑上 TRAILER 1500 步实测约 45 s(同一编码器、同样批大小);沙箱 CPU 上 OVANet 1500 步 125 s,E0′ 285 s,OVANet 每步更便宜 |
| MFCL | 约 30–90 分钟 | 约 9–27 小时 | 见下 |

**MFCL 的估计**:官方默认 50 个 epoch × 500 次迭代 = 25000 次迭代(前 3000 次只有监督 + 对比损失,后 22000 次是完整损失)。沙箱 CPU(2 线程)在 C1_folda 上实测:前一阶段 0.64 s / 次,后一阶段 1.67 s / 次,整次约 10.7 小时。换算到 GPU 有两个估计:(a) 按计算量:LeNet 主干每个样本约 1.1 亿次乘加,后一阶段每次迭代约 256 个样本的前向 + 反向,约 170 GFLOP,RTX 2060 实际 3–4 TFLOPS,约 0.05 s;加上每次迭代 96 个窗口的 CPU 增强(沙箱 0.015 s,你的笔记本可能 0.02–0.03 s),约 0.07–0.08 s / 次,整次约 30 分钟;(b) 按 E0′ 的 CPU / GPU 比例(沙箱 CPU 285 s 对你的 GPU 约 40–70 s,4–7 倍)换算,约 1.5–2.7 小时。MFCL 的大卷积在 GPU 上的加速通常比 E0′ 的小网络大,所以 (b) 偏保守。两者合起来写成 30–90 分钟,**不确定性大**。

**怎么核实**:
- 检查脚本最后一行的 `Smoke seconds`(MFCL 40 步,含启动和推断,只作参考)。
- 第一个 MFCL 正式运行开始后约 10–20 分钟,看日志里 `step 3000/25000 (...s)` 和 `step 3500/25000 (...s)` 两行:设两个秒数为 t1、t2,整次运行约 t1 + 44 × (t2 − t1) 秒。把这两行发给我也可以,我帮你算总时间。
- 每个运行结束时屏幕上的 `done ... in N s` 和 `run_info.json` 里的 `seconds` 是实际秒数。
- 如果 MFCL 每次超过 2 小时(18 次超过 36 小时)而你不能接受,先停下告诉我;缩短迭代次数属于偏离登记,需要我先另写登记再跑,不能自己改。

## 7. 文件
| 文件 | 用途 |
|---|---|
| `run_check_cmp.ps1`、`run_cmp.ps1`、`collect_cmp.ps1`、`cmp_common.ps1` | 第 3–5 步 |
| `cmp_run.py` | 一个运行(方法 × 划分 × 种子)→ `runs_cmp\<标签>\pred_cmp.npz` |
| `check_pred.py` | 每个运行后的技术检查(不算指标) |
| `cs_adapter.py` | 读取 cs 划分文件,给三个方法准备数据,写预测文件 |
| `m2_paderborn_kr_cmp.py` | E0′:原 `m2_paderborn_kr.py`(sha256 `e86d3c0e…`)加 `--lab-key`、`--save-feat-all` 两个参数(差异见上一级的 `e0p_patch.diff`) |
| `kr_modules.py`、`gpu_runtime.py` | 原样(`7dfe0e59…`、`ea887065…`) |
| `baselines_da1.py`、`etf_da.py`、`da_common.py` | OVANet 移植,原样(code-da-v2-1) |
| `mfcl_port.py` | MFCL 移植(官方代码 ChnGuiping/MFCL `e94a3924…`) |
| `mfcl_sequence_aug.py` | MFCL 官方 `datasets/sequence_aug.py`,原样 |
| `code_manifest_cmp_v1.json`、`data_sha256_cmp_v1.json` | 代码与数据的 sha256 |

运行中生成(不用发回,`collect_cmp.ps1` 只收需要的):`cmp_cache\`(E0′ 的格式转换缓存,每个划分约 70 MB)、`runs_paderborn\`(E0′ 原程序的输出和很小的权重文件)、`runs_cmp\`、`runs_check\`、日志。

## 8. 规矩(与以前相同)
1. 检查通过后不改任何文件。
2. 不因为结果低而重跑、删除或挑选运行;低 H、全部判已知、全部判未知都是有效运行。
3. 只有技术失败算无效,由脚本记录;环境性中断告诉我。
4. 结果(预测文件)只发给我;我在推送登记文件和代码清单之后才看结果。
