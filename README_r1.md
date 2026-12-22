# r1：CNN 损失 / 架构第一轮（GPU，468 个作业）

需要 ab 那次已合并好的 `D:\ab\data\ab_pump.npz`、`ab_motor.npz`（不用重新下载）。

1. 下载 https://github.com/1562706041ly-cpu/-/tree/code-r1 解压到 `D:\ab\r1_code\`；
   https://github.com/1562706041ly-cpu/-/tree/data-r1 解压到 `D:\ab\r1_download\`。
2. 检查（约 3–5 分钟）：
   ```
   Set-Location (Get-ChildItem D:\ab\r1_code -Recurse -Filter run_r1.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_r1.ps1 -Parts "D:\ab\r1_download" -Step check
   ```
3. 运行（可分几次，Ctrl+C 后重跑同一行会跳过已完成的）：
   ```
   powershell -ExecutionPolicy Bypass -File .\run_r1.ps1 -Parts "D:\ab\r1_download" -Step run
   ```
4. 收集：`powershell -ExecutionPolicy Bypass -File .\run_r1.ps1 -Step collect`，上传 `D:\ab\r1_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-r1 。
