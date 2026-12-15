# cmp-cs75：75% 转速确认实验的基线（OVANet、DCC、PLA-CLM）

**目的：** 在 100% → 75% 的 6 个划分上跑三个基线，每个基线种子 0、1、2，共 54 个运行。每个 T_eval 窗口的预测发回给我，指标在沙箱里算。
- 方法 v1、v2、v3 已经在沙箱里跑完，结果已固定，不会因为基线结果而改动。
- 登记文件是 `register_confirm_75.md`，在上一级文件夹。
- 所有命令都在 **Windows PowerShell 5.1** 里逐行运行。

## 1. 合并数据（约 5 分钟，需要约 0.5 GB 空间）
1. 打开数据分支 `data-cmp75`，点 Code → Download ZIP，解压到 `D:\DCWRU_Data\cmp75_dl`。
2. 找到合并脚本所在的文件夹并合并：
   ```powershell
   $PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
   $m = Get-ChildItem -Path D:\DCWRU_Data\cmp75_dl -Recurse -Filter merge_cmp75.py | Select-Object -First 1 -ExpandProperty DirectoryName
   Set-Location $m
   & $PY merge_cmp75.py --dest D:\DCWRU_Data\cmp75\splits_f16
   ```
3. 最后一行应为 `RESULT: ALL OK`。之后可以删掉 `cmp75_dl` 文件夹。

## 2. 下载代码并检查（约 3–5 分钟）
1. 打开代码分支 `code-cmp75`，点 Download ZIP，解压到 `D:\chuqishiyan1\cmp75_code`。
2. 进入代码文件夹并运行检查：
   ```powershell
   $c = Get-ChildItem -Path D:\chuqishiyan1\cmp75_code -Recurse -Filter run_cmp75.ps1 | Select-Object -First 1 -ExpandProperty DirectoryName
   Set-Location $c
   powershell -ExecutionPolicy Bypass -File .\run_check_cmp75.ps1
   ```
3. 通过时，最后一行是绿色的 `CHECK PASS ...`。

## 3. 正式运行
1. 先防止电脑睡眠：
   ```powershell
   powercfg /change standby-timeout-ac 0
   powercfg /change hibernate-timeout-ac 0
   ```
2. 运行全部 54 个：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_cmp75.ps1
   ```
   - 运行顺序：OVANet 18 个、DCC 18 个、PLA-CLM 18 个。
   - 中途按 Ctrl+C 停止后，再运行同一条命令，已完成的运行会自动跳过。
   - 出现红色的 `FAILED` 时不要重跑，把 `invalid_runs_cmp75.csv` 和对应的日志发给我。
   - 运行期间不要开别的 GPU 任务。

## 4. 收集与上传
1. 生成上传包：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\collect_cmp75.ps1
   ```
2. 在 GitHub 上打开结果分支 `results-cmp75`，点 Add file → Upload files，上传 `upload_cmp75.zip`。

## 5. 预计时间
| 方法 | 每个运行 | 18 个运行 |
|---|---|---|
| OVANet | 约 1.3 分钟 | 约 25 分钟 |
| DCC | 约 1.6 分钟 | 约 30 分钟 |
| PLA-CLM | 约 47 分钟 | 约 14 小时 |

**合计约 15 小时。**

**估计依据：** 窗口大小（4 通道 × 2048 点）和样本数都和 cmp_v1、cmp_v2 相同，所以直接用你的 GPU 上次的实测时间：OVANet 77 s、DCC 98 s、PLA-CLM 2790 s。

**核实方法：** 每个运行结束时，屏幕上的 `done ... in N s` 就是实际用时。
