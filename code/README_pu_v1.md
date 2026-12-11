# cmp-pu-v1:Paderborn 数据集上的三个基线(OVANet、DCC、PLA-CLM)

在 Paderborn 1500 rpm → 900 rpm 的 4 个划分上跑三个基线,把每个 T_eval 窗口的预测发回给我;指标在沙箱里算。登记文件 `register_pu_v1.md` 在上一级。所有命令都在 **Windows PowerShell 5.1** 里运行。

## 1. 下载、解压、合并数据(约 10 分钟,需要约 1 GB 空间)
1. 打开**数据分支** `data-pu-v1`,Code → Download ZIP,解压到 `D:\DCWRU_Data\pu_v1_dl`。
2. 找到数据文件夹:
   ```powershell
   Get-ChildItem -Path D:\DCWRU_Data\pu_v1_dl -Recurse -Filter merge_pu_v1.py | Select-Object -ExpandProperty DirectoryName
   ```
3. 进入输出的文件夹并合并:
   ```powershell
   cd <上一步输出的文件夹>
   & D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe merge_pu_v1.py --dest D:\DCWRU_Data\pu_v1
   ```
   最后一行应为 `RESULT: ALL OK`。之后 `pu_v1_dl` 可以删掉。

## 2. 下载代码并检查(约 5 分钟)
1. 打开**代码分支** `code-pu-v1`,Download ZIP,解压到 `D:\chuqishiyan1\pu_v1_code`。
2. 进入代码文件夹:
   ```powershell
   $c = Get-ChildItem -Path D:\chuqishiyan1\pu_v1_code -Recurse -Filter run_pu.ps1 | Select-Object -First 1 -ExpandProperty DirectoryName
   Set-Location $c
   ```
3. 检查:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_check_pu.ps1
   ```
   通过时最后一行绿色 `CHECK PASS ... Smoke seconds: ovanet=.. dcc=.. placlm=..`,**把这一行发给我**。失败时把 `runs_check_pu` 文件夹和截图发给我。

## 3. 正式运行
```powershell
powershell -ExecutionPolicy Bypass -File .\run_pu.ps1 -Methods "ovanet,dcc"
powershell -ExecutionPolicy Bypass -File .\run_pu.ps1 -Methods "placlm" -Seeds "0"
```
- 第一条:OVANet + DCC 共 24 个运行。第二条:PLA-CLM 种子 0 的 4 个运行。
- PLA-CLM 种子 1、2(8 个运行)很慢,先不跑;等我看完种子 0 再决定(登记要求 3 个种子,少跑的会在报告里写明)。
- 中途可 Ctrl+C,再运行同一条命令会跳过已完成的。红色 `FAILED` 不要自己重跑,把 `invalid_runs_pu_v1.csv` 和日志发给我。显存不够(CUDA out of memory)也算技术失败,告诉我即可。
- 运行时不要开其他 GPU 任务;睡眠设置同上次(`powercfg /change standby-timeout-ac 0`)。

## 4. 收集与上传
```powershell
powershell -ExecutionPolicy Bypass -File .\collect_pu.ps1
```
把 `upload_pu_v1.zip` 传到结果分支 `results-pu-v1`(Add file → Upload files → Commit changes)。

## 5. 预计时间与估计方法
| 方法 | 每个运行 | 合计 |
|---|---|---|
| OVANet | 4–6 分钟 | 12 个约 1 小时 |
| DCC | 5–8 分钟 | 12 个约 1–1.5 小时 |
| PLA-CLM | 约 3–5 小时 | 种子 0 的 4 个约 12–20 小时 |

估计方法:上次你的 GPU 上 OVANet 77 s、DCC 98 s、PLA-CLM 2790 s(输入 4 通道 × 2048 点)。这次输入是 3 通道 × 8192 点,长 4 倍。沙箱 CPU 上 PLA-CLM 每步从 2.55 s 变成 14.7 s(5.8 倍),按同一倍数换算为每次约 4.5 小时;OVANet、DCC 的小编码器加速比低一些,按 3–4 倍估。**核实**:PLA-CLM 第一个运行开始后看日志 `step 500/10000 ... (N s)`,总时间约 N × 20 秒,把这行发给我。
