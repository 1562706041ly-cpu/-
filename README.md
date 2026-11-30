# code-da-v2-1：E2、E3、E4（固定 ETF）与基线 TRAILER、NCDLR、OVANet（预注册 prereg-da-v1，附录 A2、A2.1）

**v2-1 修订**：v2 在 Windows 上单元测试出现 9 个 `PermissionError [WinError 32]`（测试结束删除临时目录时，临时 VMD 库 `bank.npy` 还被内存映射着；Linux 允许删除，Windows 不允许）。v2-1 只改了测试和 `etf_da.py` 里 `VmdBank` 的 `close()`；训练逻辑、数值结果、三个未改动文件均不变，新方法与基线在此之前都没有运行过。详见 `addendum_A2_1.md` 的修订说明。

这个文件夹解压后可以直接使用，不需要其他代码文件。所有命令都在 **Windows PowerShell 5.1** 里运行（开始菜单里的"Windows PowerShell"，不是 PowerShell 7，也不是 cmd）。

默认路径（脚本参数可改，见第 7 节）：
- Python：`D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe`
- 数据根目录：`D:\DCWRU_Data\Paderborn_Experiment`
- 划分文件：`D:\DCWRU_Data\Paderborn_Experiment\centrifugal\splits_da_v2\motor2_100_ch1245_{C1,C2,C3}_fold{1,3}.npz`
- VMD 库：`D:\DCWRU_Data\Paderborn_Experiment\centrifugal\pool\pool_motor2_100_ch1245_vmd.npy`，以及同名的 `pool_motor2_100_ch1245_vmd.json`。**这个位置是假设**：我是从数据包 README（"窗口池、VMD 库、对数谱都不变"，放在 `centrifugal\pool\`）推断的，没有在你的电脑上核对过。请先按第 1 节第 3 步确认；如果不在那里，所有用到它的脚本都加参数 `-VmdBank <实际路径>`。

## 0. 总体顺序（一共 6 个阶段，必须按顺序）
| 顺序 | 阶段 | 脚本 | 需要 GPU | 运行个数 |
|---|---|---|---|---|
| 1 | (a) 检查：哈希、单元测试、E0 回归（H 必须仍是 0.694737）、6 个新方法各 40 步冒烟 | `run_check_da2.ps1` | 是 | 1 个 E0 回归 + 6 个冒烟 |
| 2 | (b1) E4 超参数选取（只用源域的伪目标划分） | `run_select_etf.ps1` | 是 | 18 组 × 8 个伪划分 = 144 |
| 3 | (c1) TRAILER 温度 τ 选取（只用源域的伪目标划分） | `run_select_trailer.ps1` | 是 | 3 个 τ × 8 个伪划分 = 24 |
| 4 | (b2) E2、E3、E4 正式批处理 | `run_batch_etf.ps1` | 是 | 3 方法 × 6 划分 × 3 种子 = 54 |
| 5 | (c2) 基线 TRAILER、NCDLR、OVANet 正式批处理 | `run_batch_baselines.ps1` | 是 | 3 方法 × 6 划分 × 3 种子 = 54 |
| 6 | 汇总与分析（P1、P2、比较行） | `run_analysis_da2.ps1` | 否 | 无训练 |

(b) 和 (c) 是两条相互独立的线（E4 的线、基线的线），但**顺序有一条硬规定**：A2 第 7 节第 3 条要求基线的超参数选取在**任何 E4 的 T_eval 结果产生之前**完成并冻结。所以 TRAILER 的 τ 选取（第 3 步）必须在 E2/E3/E4 正式批处理（第 4 步）之前做完。`run_batch_etf.ps1` 会检查 `hparams_TRAILER.json`，没有就拒绝运行。

**最重要的三条规矩**
1. `run_check_da2.ps1` 通过（生成 `check_PASS.txt`）之后，**不要修改本文件夹里的任何代码文件**（.py、.ps1、tests、README.md、results_da1）。改了任何一个字节，所有后续脚本都会拒绝运行（这是预注册冻结的要求）。
2. **不要因为 H 低就重跑**，也不要删掉任何结果、日志、`invalid_runs_A2_1.csv`、`hparams_*.json`。低 H、塌缩、全部判未知都是有效运行。
3. 选取（`hparams_E4.json`、`hparams_TRAILER.json`）一旦生成就冻结，看到正式结果后不得重选。

## 1. 准备（每次打开新的 PowerShell 窗口都要做第 2 步）
1. 把 `code-da-v2-1.zip` 解压。解压后得到一个文件夹 `code-da-v2-1`，里面直接就是本 README 和各个 .ps1 文件。下面假设你解压到 `D:\chuqishiyan1\code-da-v2-1`（换成你实际的位置即可；路径里最好不要有空格和中文）。
2. 打开 Windows PowerShell，进入该文件夹：
   ```powershell
   cd D:\chuqishiyan1\code-da-v2-1
   ```
   确认位置正确：
   ```powershell
   dir run_check_da2.ps1
   ```
   预期：列出一个文件 `run_check_da2.ps1`。如果显示"找不到路径"，说明 cd 的位置不对（可能多了一层 `code-da-v2-1\code-da-v2-1`）。
3. 确认数据与 VMD 库的位置（逐行复制运行，每行都应该输出 `True`）：
   ```powershell
   Test-Path D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe
   Test-Path D:\DCWRU_Data\Paderborn_Experiment\centrifugal\splits_da_v2\motor2_100_ch1245_C1_fold1.npz
   Test-Path D:\DCWRU_Data\Paderborn_Experiment\centrifugal\pool\pool_motor2_100_ch1245_vmd.npy
   Test-Path D:\DCWRU_Data\Paderborn_Experiment\centrifugal\pool\pool_motor2_100_ch1245_vmd.json
   ```
   如果第 3、4 行是 `False`：找到你电脑上 VMD 库的实际位置（文件名以 `_vmd.npy` 结尾，sha256 以 `0170fc64` 开头），之后每个命令后面加 `-VmdBank 实际路径\pool_motor2_100_ch1245_vmd.npy`（`.json` 必须和 `.npy` 在同一个文件夹、同一个主文件名）。如果找不到，先停下来告诉我。
4. 确认 GPU 空闲：关闭其他用 GPU 的程序（游戏、其他训练、占显存的浏览器标签）。可选：`nvidia-smi` 看显存占用。

## 2. 阶段 (a)：检查（约 1 次 E0 训练 + 6 个短运行 + 单元测试）
```powershell
powershell -ExecutionPolicy Bypass -File .\run_check_da2.ps1
```
脚本依次做：
1. 打印三个未改动文件的 sha256，并核对 `code_manifest_A2_1.json` 里所有文件的 sha256。预期输出（前三行，顺序可能不同）：
   ```
   m2_paderborn_kr.py sha256 e86d3c0e737616eeb948e59e7941b67c1c8514c6995af7f170fd2bc991383005
   kr_modules.py sha256 7dfe0e59aed59963b03386fd78a0d00ef4966d2d776d6846112385f1b88a303f
   gpu_runtime.py sha256 ea887065b94e6c07692121bbd249012d36b808ebc914283050afc9d52d075046
   code manifest OK (.. files)
   ```
   出现 `STOP:` 就说明文件被改过或缺失，把整个窗口的输出截图发我。
2. `== unit tests ==`：在 CPU 上跑单元测试（用真实的 C1_fold1 划分做几个短运行），输出写到 `log_unittest.txt`，屏幕上显示最后几行，预期以 `OK` 结尾（例如 `Ran 111 tests in ...s` 下一行 `OK`）。失败时显示 `UNIT TESTS FAILED`，把 `log_unittest.txt` 发我。
3. `===== DA2_REG_E0_C1_f1_seed0_all =====`：用**未改动**的 `m2_paderborn_kr.py` 重跑 E0 回归（C1_fold1，种子 0，评估全部 800 个窗口，与 A1.1 的回归检查同一命令）。完成后打印 `regression_result.txt` 的内容，预期最后几行：
   ```
   known_acc=... unk_recall=... H=0.694737
   target=0.694737 tol=0.005 |dH|=0.000000
   RESULT: PASS
   ```
   H 应该和 A1.1 一样是 0.694737（同一台机器、同一代码、同一数据）。如果 `RESULT: FAIL`，脚本停止，**不要开始任何批处理**，把 `regression_result.txt` 和 `log_DA2_REG_E0_C1_f1_seed0_all.txt` 发我。
4. `===== SMOKE_e2 =====` 到 `===== SMOKE_ovanet =====`：六个新方法在 GPU 上各跑 40 步（结果在 `smoke_runs\`，H 没有意义，不要引用）。任何一个失败会显示 `SMOKE FAIL`，把 `log_SMOKE_*.txt` 全部发我。
5. 全部通过后显示绿色：
   ```
   CHECK PASS: check_PASS.txt written. Next: run_select_etf.ps1, run_select_trailer.ps1, run_batch_etf.ps1, run_batch_baselines.ps1, run_analysis_da2.ps1
   ```

**阶段 (a) 完成后发回给我**：`check_PASS.txt`、`regression_result.txt`、`log_unittest.txt`、`log_SMOKE_e2.txt` 到 `log_SMOKE_ovanet.txt`（6 个）、`log_DA2_REG_E0_C1_f1_seed0_all.txt`。我核对后会把回归结果写进 A2.1 并推送，**在我确认之前不要开始阶段 (b)**（预注册规定：A2.1 推送之前不得开始任何新方法或基线运行，包括超参数选取运行）。

如果中途断了：直接重新运行同一个命令。E0 回归的结果已存在时只重新核对，不重跑（要强制重跑就删除 `runs_paderborn\DA2_REG_E0_C1_f1_seed0_all` 文件夹）。

## 3. 阶段 (b1)：E4 超参数选取
```powershell
powershell -ExecutionPolicy Bypass -File .\run_select_etf.ps1
```
- 只读 C1、C2 的 fold1、fold3 划分文件里的**源域**数组，构造 8 个伪目标划分（A2.1 第 7 节），不读任何目标域窗口。18 组 (τ, γ, (q_hi, q_lo)) × 8 = 144 个 1500 步运行，种子 0。
- 屏幕只显示开始行 `===== selection e4 (resumable; log log_select_e4.txt) =====`，进度写在 `log_select_e4.txt`。另开一个 PowerShell 窗口看进度：
  ```powershell
  cd D:\chuqishiyan1\code-da-v2-1
  Get-Content log_select_e4.txt -Wait -Tail 5
  ```
  脚本已设置 `PYTHONUNBUFFERED=1`，日志逐行写出。注意：Windows PowerShell 5.1 的 `*>` 重定向写出的日志文件是 UTF-16LE 编码，`Get-Content`、`Select-String` 能正常读；把日志发回来时无需转换，我会按 UTF-16 读取。
  每完成一个运行会有一行 `[select e4] g05 {...} <伪划分名>: known_recall_mean=0.xxxx (123s)`，括号里是该运行的秒数。
- 结束时显示 `done in N min: hparams_E4.json written.`。
- 可以随时 Ctrl+C 停止；再运行同一命令会从缓存（`hparam_cache\e4\`）继续，已完成的不会重跑。缓存条目带有步数、冒烟标记、种子、VMD 库哈希和全部 `.py` 的哈希；与当前运行不符（例如别的步数、冒烟运行留下的缓存、代码不同）时脚本会报 `stale or foreign cache entry` 并停止，不会静默复用。遇到这个报错请把它发给我，不要自己删缓存。`hparams_E4.json` 生成后再运行会显示"already exists: the selection is frozen"并直接退出。
- 已知性质（A2.1 第 7 节已预先写明）：伪目标里没有未知类窗口，指标偏向分位数 (5,1)。这是预注册接受的，不要因此改动。

**发回**：`hparams_E4.json`、`log_select_e4.txt`。

## 4. 阶段 (c1)：TRAILER 温度选取（必须在阶段 (b2) 之前）
```powershell
powershell -ExecutionPolicy Bypass -File .\run_select_trailer.ps1
```
- τ ∈ {0.3, 0.1, 0.5} × 8 个伪划分 = 24 个 1500 步运行，不用 VMD 库。进度在 `log_select_trailer.txt`（每行 `[select trailer] ...`），缓存 `hparam_cache\trailer\`，可中断续跑。
- 结束时显示 `done in N min: hparams_TRAILER.json written, selected tau=0.x.`。
- （`run_select_etf.ps1 -Which trailer` 做的是同一件事，二选一，不要两个都跑。）

**发回**：`hparams_TRAILER.json`、`log_select_trailer.txt`。

## 5. 阶段 (b2)：E2、E3、E4 正式批处理
```powershell
powershell -ExecutionPolicy Bypass -File .\run_batch_etf.ps1
```
- 启动时检查：代码哈希、`check_PASS.txt`、`hparams_E4.json`（不是冒烟文件）、`hparams_TRAILER.json` 已存在。然后打印 `hyper-parameters (frozen): tau=... gamma=... q_hi=... q_lo=...`。
- 顺序是"种子 0 的全部 18 个运行，再种子 1，再种子 2"，所以中途停下时已有完整的种子。每个运行显示 `===== DA2_E4_C1_f1_seed0 =====` 这样的标题，日志在 `log_DA2_E4_C1_f1_seed0.txt`，结果在 `runs_paderborn\DA2_E4_C1_f1_seed0\results_exp2.json`。日志末尾的 `[RESULT] e4 H=... (XXXs)` 是该运行的秒数。
- 结束时显示 `done in N min: valid or skipped-done 54, failed/skipped-failed 0`。
- 某个运行技术性失败（异常退出、nan/inf、结果文件缺失或步数不足）会显示红色 `FAILED` / `NON-FINITE` / `RESULT CHECK FAILED`，并记入 `invalid_runs_A2_1.csv`，批处理继续下一个。如果失败发生在结果文件已写出之后（例如检查失败），该运行文件夹会被移到 `runs_paderborn\_failed\<标签>_attemptN`，不再算作已完成，也不进入分析；文件夹保留作记录，不要删。**不要手动重跑**。
- 只有"环境性中断"（断电、进程被杀、启动即显存不足且没有任何输出）允许重跑 1 次，方法是先把情况告诉我，再用：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\run_batch_etf.ps1 -RetryTags DA2_E4_C1_f1_seed0
  ```
- 停止与续跑：Ctrl+C 停止；重新运行同一命令，已有 `results_exp2.json` 的运行会显示 `skip (done)` 被跳过。被 Ctrl+C 打断的那一个运行没有结果文件，会自动从头重跑一次（这算一次环境性中断，请把它的标签告诉我，我记进附录）。

**发回**：`invalid_runs_A2_1.csv`（如果存在）、全部 `log_DA2_E2_*.txt`、`log_DA2_E3_*.txt`、`log_DA2_E4_*.txt`，以及 `runs_paderborn\DA2_E2_*`、`DA2_E3_*`、`DA2_E4_*` 文件夹里的 `results_exp2.json`（也可以直接把整个 `runs_paderborn` 里这些文件夹打包；检查点文件很大时可以不发）。

## 6. 阶段 (c2)：基线正式批处理
```powershell
powershell -ExecutionPolicy Bypass -File .\run_batch_baselines.ps1
```
- 检查同上（TRAILER 需要 `hparams_TRAILER.json`）。运行标签 `DA2_TRAILER_*`、`DA2_NCDLR_*`、`DA2_OVANET_*`，结果和日志的位置、失败处理、续跑方式与第 5 节完全相同。基线不用 VMD 库。
- 可以和第 5 节交换先后（只要第 4 节已完成），但**不要同时运行两个批处理**（同一块 6 GB 显卡，会互相抢显存）。

**发回**：`invalid_runs_A2_1.csv`、`log_DA2_TRAILER_*.txt`、`log_DA2_NCDLR_*.txt`、`log_DA2_OVANET_*.txt` 和对应的 `results_exp2.json`。

## 7. 汇总与分析
```powershell
powershell -ExecutionPolicy Bypass -File .\run_analysis_da2.ps1
```
- 不需要 GPU，几秒钟。可以在任何时候运行（批处理没跑完时也行，结果里会写每组有几个运行，并标出 `WARNING: fewer than 18 runs in an arm`）。
- `summarize_da2.py` 把 `runs_paderborn\DA2_*` 汇总成 `summary_da2.csv`（每个运行的主规则一行，E2、E4、TRAILER、NCDLR 的次要规则另一行，`primary` 列为 0）。
- `analyze_da2.py` 读 `summary_da2.csv`、`results_da1\summary_da1.csv`（E0、E0′ 的 36 个运行，脚本核对 sha256 `5429d257…`）和 `invalid_runs_A2_1.csv`，写 `analysis_da2.txt` 与 `analysis_da2.json`：
  - 各方法划分级均值（H、已知准确率、未知召回、已知逐类召回均值、已知误判为未知、未知聚类准确率、NMI），fold1 与 fold3 的描述；
  - 比较行（差值、对 6 个划分自助法 10000 次的 95 % 区间、18 个配对运行中更高的个数）：E0′ − E0、E4 − E0′、E4 − E3、E4[k-means 规则] − E0′ 与 − E3、E3 − E0′、E2 − E0′、E4 − 各基线、各基线 − E0′；
  - P1、P2 判定（预注册第 6 节，用各方法的主规则：E4 最近未知槽，E3 k-means）；
  - 两遍：完全案例（主表）与敏感性分析（无效运行的 H 记 0）。
- 在还没有 E2 到 E4 和基线结果时运行，它只输出 E0、E0′，其中 `E0' - E0 H +0.014 [-0.041, +0.061] higher 13/18` 与 A2 第 1 节一致（这一行在沙箱里已核对）。

**发回**：`summary_da2.csv`、`analysis_da2.txt`、`analysis_da2.json`。

## 8. 参数（所有 .ps1 通用）
| 参数 | 默认 | 说明 |
|---|---|---|
| `-PY` | `D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe` | Python 解释器 |
| `-DataRoot` | `D:\DCWRU_Data\Paderborn_Experiment` | 数据根目录 |
| `-Splits` | `<DataRoot>\centrifugal\splits_da_v2` | 划分文件目录（文件名 `motor2_100_ch1245_{C}_fold{n}.npz`） |
| `-VmdBank` | `<DataRoot>\centrifugal\pool\pool_motor2_100_ch1245_vmd.npy` | VMD 库（假设的位置，见文首）；基线脚本没有这个参数 |
| `-Seeds`、`-Methods` | `0,1,2`；`e2,e3,e4` 或 `trailer,ncdlr,ovanet` | 只在调试时改；正式运行用默认值 |
| `-RetryTags` | 空 | 环境性中断的 1 次重跑 |
| `-SkipGate` | 关 | 只用于调试，正式运行**不要用** |

例：VMD 库在别处时
```powershell
powershell -ExecutionPolicy Bypass -File .\run_check_da2.ps1 -VmdBank E:\data\pool_motor2_100_ch1245_vmd.npy
```

## 9. 线程、显存、运行时间
- 脚本自动设置 `PUMP_DEVICE=cuda`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS` 都为 2，进程优先级 BelowNormal；Python 里 `torch.set_num_threads(2)`；代码不使用 DataLoader 工作进程。运行时电脑可以正常做轻量的事情，但不要同时开其他训练。
- 显存：批大小 128 个窗口（32 有标签 + 96 无标签），模型很小，在 RTX 2060 6 GB 上预计够用，但**没有实测**。如果日志里出现 `CUDA out of memory`：该运行会记为失败；先关掉其他占显存的程序，把日志发我，由我判断是否属于"启动即显存不足"的环境性中断（可用 `-RetryTags` 重跑 1 次）。不要自己改批大小或代码。
- 内存：E3、E4 和 E4 选取每个运行都会把 VMD 库按需映射读取，并计算一次它的 sha256（库有几 GB 时，这一步每个运行可能要几十秒）。16 GB 内存预计够用，未实测。
- **运行时间完全没有测量过**（沙箱没有 GPU）。沙箱 CPU 上 40 步的冒烟大约 10 到 25 秒；按此粗略猜测，GPU 上一个 1500 步运行可能是几分钟到二十分钟，所以：选取 E4 144 个运行可能要十几小时到两天，TRAILER 选取 24 个运行几小时，两个正式批处理各 54 个运行可能各要一天左右。这些只是猜测。**测量方法**：第一个运行完成后看它日志末尾 `[RESULT] ... (XXXs)`（批处理）或 `log_select_e4.txt` 里每行括号中的秒数，乘以运行个数即得总时间。请把第一个运行的秒数告诉我。

## 10. 不要做的事
- 不要在 `check_PASS.txt` 生成之后修改任何代码文件（包括本 README 和 tests 文件夹）。
- 不要因为 H 低、结果难看而重跑、删除或排除任何运行。
- 不要删除 `invalid_runs_A2_1.csv`、`hparams_E4.json`、`hparams_TRAILER.json`、`hparam_cache`、`runs_paderborn` 或任何日志。
- 不要在 A2.1 推送之前开始阶段 (b)、(c)；不要在 `hparams_TRAILER.json` 生成之前开始 E2/E3/E4 正式批处理（脚本也会拦住）。
- 不要正式运行时使用 `-SkipGate`。
- 不要同时运行两个训练脚本。

## 11. 文件
| 文件 | 用途 |
|---|---|
| `m2_paderborn_kr.py`、`kr_modules.py`、`gpu_runtime.py` | 与 code-da-v1 相同，未改动（sha256 见第 2 节）；E0 回归只用这三个文件 |
| `verify_bytecode.py`、`verify_log.txt`、`ref\gpu_runtime_original.cpython-311.pyc` | 与 code-da-v1 相同（`gpu_runtime.py` 重建核对记录） |
| `check_regression.py`、`compare_splits.py`、`summarize_da1.py`、`run_batch_da1.ps1` | 与 code-da-v1 相同，留作参考；本阶段不需要运行 `run_batch_da1.ps1` |
| `da_common.py` | 数据读取、有标签抽样（与原脚本相同）、伪目标划分、k-means 规则、评估与结果写入 |
| `etf_da.py` | E2、E3、E4：编码器、ETF 头、BYOL、门控、KL 松弛均衡分配、第三章强视图、推理 |
| `baselines_da1.py` | TRAILER、NCDLR、OVANet 的移植 |
| `m2_da_v2.py` | 单个运行的入口（`--method e2/e3/e4/trailer/ncdlr/ovanet`） |
| `select_hparams_etf.py` | E4 与 TRAILER 的超参数选取（只用源域伪目标划分） |
| `check_run.py` | 单个运行的技术性有效检查（不看 H） |
| `summarize_da2.py`、`analyze_da2.py` | 汇总与分析 |
| `results_da1\summary_da1.csv` | E0、E0′ 的 36 个运行（A2 第 0 节，sha256 `5429d257…`） |
| `make_manifest.py`、`code_manifest_A2_1.json` | 代码冻结清单（列出所有代码文件、本 README 与 `results_da1\summary_da1.csv` 的 sha256；不包含清单本身）；所有 .ps1 启动时核对 |
| `da2_common.ps1` | .ps1 共用函数（哈希核对、门文件、运行与无效记录），不单独运行 |
| `run_check_da2.ps1`、`run_select_etf.ps1`、`run_select_trailer.ps1`、`run_batch_etf.ps1`、`run_batch_baselines.ps1`、`run_analysis_da2.ps1` | 各阶段脚本 |
| `tests\*.py` | 单元测试（由 `run_check_da2.ps1` 运行）；`helpers_synth.TempDir` 在任何系统上模拟 Windows 的"文件仍被打开或映射就不能删除"规则 |

运行后会新出现：`runs_paderborn\`、`smoke_runs\`、`hparam_cache\`、`log_*.txt`、`check_PASS.txt`、`regression_result.txt`、`invalid_runs_A2_1.csv`（只有失败时）、`hparams_E4.json`、`hparams_TRAILER.json`、`summary_da2.csv`、`analysis_da2.txt`、`analysis_da2.json`。这些不在冻结清单里，不影响哈希核对。

## 12. 在沙箱里测过什么、没有测过什么（如实说明）
沙箱：Linux，Python 3.11，CPU 版 torch 2.15.0、scikit-learn 1.9.1、numpy 2.4.6、scipy 1.17.1，**没有 GPU，没有 PowerShell**。

测过的：
- 全部 `.py` 的 `py_compile`；单元测试全部通过（`python -m unittest discover -s tests`，CPU，2 线程）。其中包括：ETF 两两余弦；KL 松弛均衡分配的 7 项检查（A2.1 第 3 节）；门控与留一安装校准；k-means 规则；伪目标划分只用源域数组；选取规则与可续跑缓存；标签打乱、T_eval 置换、以及把 T_eval 整体换成不同数据的泄漏检验（e2、e3、e4 和三个基线，训练产物逐元素相同）；默认 1500 步调度（预热 300、斜坡 200、12 次刷新、K = 5/3）；第二阶段损失的组成与手算值；推理规则的方向与簇号；真实运行不带 `--hparams` 时被拒绝；NaN 注入使运行以非零状态退出；真实 C1_fold1 上的有标签抽样与原脚本的 `labeled_idx` 一致；分析脚本复现 A2 第 1 节（E0 H 0.651，E0′ 0.665，差 +0.014，区间 [−0.041, 0.061]，13/18）以及 P1、P2 判定逻辑的合成数据检验。
- 真实 C1_fold1 划分上，e2、e3、e4、trailer、ncdlr、ovanet 各 40 步 CPU 冒烟运行正常结束（e3、e4 用的是测试里合成的 VMD 库）；H 没有意义。
- 三个未改动文件的 sha256 与 code-da-v1 一致；NCDLR、TRAILER 的最优传输部分与官方代码逐次对照（见 A2.1 第 9 节 X16）。
- `.ps1` 只检查了：纯 ASCII、括号配对、关键字符串存在。

没有测过的（只能在你的电脑上检查）：
- **任何 .ps1 都没有真正运行过**（沙箱没有 PowerShell）。第一次运行如果出现 PowerShell 语法错误，把整个窗口输出发我。
- 任何 GPU 运行、CUDA 路径、6 GB 显存是否够、BelowNormal 优先级。
- E0 回归 H = 0.694737：沙箱只证明了三个文件逐字节未变，H 值只能在你的 GPU 上由阶段 (a) 检查。
- 真实 VMD 库（sha256 `0170fc64…`）的读取、形状、计算 sha256 的耗时。
- 1500 步完整运行、选取的 144 + 24 个运行，以及所有运行时间。
- 写 `invalid_runs_A2_1.csv` 的 PowerShell 代码。

到目前为止，E2、E3、E4 和三个基线**没有任何运行**（包括选取运行）。
