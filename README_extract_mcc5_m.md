# 齿轮箱 M 级特征提取（A2 的确认数据）

读 MCC5 压缩包里 health + 6 种 M 级故障的 84 个 CSV（这些 M 级文件的振动列以前从没读过）。规则与上次的 `extract_mcc5.py` 完全相同（本包内附带原文件，原样调用），只换了类别清单。

## 步骤
1. 下载本分支（Code → Download ZIP），解压，例如放到 `D:\chilunxiang\extract_m\`。
2. PowerShell 里一行一行运行：
   ```
   Set-Location (Get-ChildItem D:\chilunxiang\extract_m -Recurse -Filter run_extract_mcc5_m.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_extract_mcc5_m.ps1 -Zip "D:\chilunxiang"
   ```
   - 默认 Python：`D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe`；不在这里时加 `-PY "<python.exe 完整路径>"`。
   - 输出在 `D:\chilunxiang\mcc5_m_features\`。
3. 看到绿色 `finished in ... min` 后，**现在只上传**下面这些文件到 https://github.com/1562706041ly-cpu/-/tree/results-mcc5m-features （Add file → Upload files，可一次拖多个）：
   - `feat_m_open3000.npz`
   - `win_m_3000_part00.npz`、`win_m_3000_part01.npz` ……（3000 rpm 的全部 part）
   - `manifest_mcc5_m.json`
   - `log_extract_mcc5_m.txt`
4. **不要上传（封存）**：`feat_m_sealed.npz`、`win_m_1000_part*.npz`、`win_m_2000_part*.npz`。等 A2 冻结后我会告诉你什么时候上传。

## 预计时间：约 5–9 分钟
- 压缩包 sha256 校验 1–3 分钟（与上次相同）。
- 84 个文件：上次你电脑上 96 个文件共 311 s（约 3.2 s / 个），这次约 84 × 3.2 ≈ 270 s，加上窗口降采样约 0.5 分钟。
- 屏幕上每个文件打印 `[k/84] 文件名: x segments, y windows, z s`，可以按此核对；最后一行 `done in … s` 是总用时。
- 最多 4 个 CPU 线程、低优先级、不用 GPU。别点 PowerShell 窗口内部（标题出现"选择"时按 Esc）。
- 需要约 0.5 GB 空闲磁盘。每个 part 文件 < 25 MB（GitHub 网页上传上限）。

## 出问题时
红色 `STOP` 或 `extraction failed`：把 `log_extract_mcc5_m.txt` 或截图发给我。
