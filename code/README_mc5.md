# MCC5 1000 rpm 基线（OVANet、DCC、PLA-CLM）

**目的：** 3000 → 1000 rpm 的 6 个划分（M0–M5），每个基线种子 0、1、2，共 54 个运行。每个 T_eval 窗口的预测发回给我，指标在沙箱里算。基线配置与离心泵 cmp_v1 / cmp_v2 / cmp75 相同；只改了输入：6 个振动通道、每窗 2048 点（方案 A：每转 128 点）。

**这一步不需要上传 1000 rpm 的数据。** 划分文件由 `make_splits_mc5.ps1` 在你电脑上用本地的 `win_mcc5_3000.npz`、`win_mcc5_1000.npz` 生成。

## 步骤（PowerShell 里一行一行运行）
1. 进入代码文件夹（按你解压的位置）：
   ```
   Set-Location (Get-ChildItem D:\chilunxiang -Recurse -Filter run_mc5.ps1 | Select-Object -First 1).DirectoryName
   ```
2. 生成划分文件（CPU，约 3–10 分钟，需要约 0.8 GB 磁盘）：
   ```
   powershell -ExecutionPolicy Bypass -File .\make_splits_mc5.ps1
   ```
3. 冒烟检查（GPU，每个基线 40 步，约 2–5 分钟）：
   ```
   powershell -ExecutionPolicy Bypass -File .\run_check_mc5.ps1
   ```
   看到绿色 `CHECK PASS` 再继续。
4. 正式运行（GPU，约 15 小时，可中断后重跑同一命令续跑）：
   ```
   powershell -ExecutionPolicy Bypass -File .\run_mc5.ps1
   ```
5. 收集结果：
   ```
   powershell -ExecutionPolicy Bypass -File .\collect_mc5.ps1
   ```
   把 `upload_mc5.zip` 上传到 https://github.com/1562706041ly-cpu/-/tree/results-mc5 。

## 预计时间（按离心泵 75 % 那次在你电脑上的实测）
- OVANet 约 77 s / 次，DCC 约 91–100 s / 次，PLA-CLM 约 2750–2900 s（约 47 分钟）/ 次。
- 这次每个划分源域约 2800 窗口、目标约 1900 窗口，与 75 % 那次（各约 2240）相近；输入从 4 通道变成 6 通道，只影响第一层卷积，所以单次时间按相同估计。
- 合计：OVANet 18 × 77 s ≈ 23 分钟，DCC 18 × 95 s ≈ 29 分钟，PLA-CLM 18 × 47 分钟 ≈ 14 小时，**总计约 15 小时**。每个运行结束会打印 `done ... in N s`，可以用它核对。
- 运行时不要点 PowerShell 窗口内部；最好先关掉"快速编辑模式"（右键标题栏 → 属性 → 选项）。

## 注意
- 冒烟检查和正式运行都会核对代码哈希（`code_manifest_mc5.json`）和划分文件哈希（`data_sha256_mc5.json`，由第 2 步生成）。
- 不要上传 `feat_mcc5_sealed1000.npz`；解封时我会单独告诉你。
