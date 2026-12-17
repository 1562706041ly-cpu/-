# 离心泵补充迁移任务的基线（OVANet、DCC，用户 GPU）

4 个任务（50→100、75→100、50→75、75→50）× 6 个划分 × 种子 0、1、2 × 2 个基线 = **144 个运行**。配置与 cmp75 完全相同，只是数据换成新任务。登记见 `register_mt.md`。

## 前提
MCC5 的基线（run_mc5.ps1）**跑完之后**再开始，避免两个任务抢 GPU。

## 步骤（PowerShell，一行一行粘贴）
1. 下载两个分支并解压：代码 `code-cmt`，数据 `data-cmt`（3 个 pool_mt_f16.npz.part 文件，共约 126 MB）。
2. 进入代码文件夹：
   ```
   Set-Location (Get-ChildItem D:\ -Recurse -Filter run_mt.ps1 -ErrorAction SilentlyContinue | Select-Object -First 1).DirectoryName
   ```
3. 生成 24 个划分文件（CPU，约 2–5 分钟，需要约 1.8 GB 磁盘）。`-Parts` 填数据分支解压后的文件夹：
   ```
   powershell -ExecutionPolicy Bypass -File .\make_splits_mt.ps1 -Parts "D:\DCWRU_Data\--data-cmt"
   ```
4. 冒烟检查（GPU，约 1–2 分钟），看到绿色 `CHECK PASS` 再继续：
   ```
   powershell -ExecutionPolicy Bypass -File .\run_check_mt.ps1
   ```
5. 正式运行（GPU）：
   ```
   powershell -ExecutionPolicy Bypass -File .\run_mt.ps1
   ```
6. 收集并上传：
   ```
   powershell -ExecutionPolicy Bypass -File .\collect_mt.ps1
   ```
   把 `upload_mt.zip` 上传到 https://github.com/1562706041ly-cpu/-/tree/results-cmt

## 预计时间
- 按 75 % 那次在你电脑上的实测：OVANet 约 77 s / 次，DCC 约 91–100 s / 次。每个划分的窗口数（约 2240 + 2240）和那次相同。
- 72 × 77 s ≈ 1.5 小时，72 × 95 s ≈ 1.9 小时，**合计约 3.5 小时**。屏幕上每个运行结束会打印 `done ... in N s`，可以据此核对。
- 先关掉 PowerShell 的"快速编辑模式"（右键标题栏 → 属性 → 选项），运行时不要点窗口内部。
