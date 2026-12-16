# MCC5 特征提取（第 1 步）

读 96 个 CSV（8 类 × 12 个文件），截取 1000 / 2000 / 3000 rpm 的高负载稳定段，按键相做阶次重采样、切窗口、算 261 个特征。规则见 `register_mcc5_v1.md`。

## 步骤
1. 下载本分支，解压，例如放到 `D:\chilunxiang\extract\`。
2. PowerShell 里**一行一行**运行（第 1 行进入 `run_extract_mcc5.ps1` 所在的文件夹）：
   ```
   Set-Location (Get-ChildItem D:\chilunxiang\extract -Recurse -Filter run_extract_mcc5.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_extract_mcc5.ps1 -Zip "D:\chilunxiang"
   ```
   - 默认使用你跑基线的 Python：`D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe`。不在这个位置时加 `-PY "<python.exe 的完整路径>"`。
   - 输出在 `D:\chilunxiang\mcc5_features\`。
3. 结束时看到绿色 `finished in ... min`。**只上传这 3 个文件**到 https://github.com/1562706041ly-cpu/-/tree/results-mcc5-features ：
   - `feat_mcc5_open.npz`（3000 + 2000 rpm 的特征）
   - `manifest_mcc5_features.json`
   - `log_extract_mcc5.txt`
4. **不要上传** `feat_mcc5_sealed1000.npz`（1000 rpm 是封存数据）和 `win_mcc5_*.npz`（给 GPU 基线用的窗口，留在本地）。

## 预计时间：约 10–25 分钟
- sha256 校验约 1–3 分钟。
- 96 个文件：沙箱里同样大小的模拟文件每个 1.2–1.6 s（读 CSV + 滤波 + 重采样 + 特征）。上次结构检查在你电脑上平均约 4 s / 个，但用的是旧的 Python 3.6；这次用 3.11 读 CSV 会更快。按每个 4–10 s 估计，共 6–16 分钟。
- 屏幕上每个文件会打印 `[k/96] 文件名: x segments, y windows, z s`，可以按此推算剩余时间。
- 最多 4 个 CPU 线程、低优先级、不用 GPU。电脑可以照常用，但别点 PowerShell 窗口内部（标题出现"选择"时按 Esc）。
- 需要约 0.5–1 GB 空闲磁盘（主要是 `win_mcc5_*.npz`）。

## 出问题时
红色 `STOP` 或 `extraction failed`：把 `log_extract_mcc5.txt` 或屏幕截图发给我。
