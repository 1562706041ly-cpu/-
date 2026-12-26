# r2a：重跑 X 并计算 Q 候选指标（GPU，144 个作业）
不用下载数据：用 `D:\ab\data` 里的 4 个数据包（r1 检查时合并好的），脚本会核对 sha256。
1. 下载 https://github.com/1562706041ly-cpu/-/tree/code-r2a 解压到 `D:\r2a\`。
2. PowerShell：
   ```
   Set-Location (Get-ChildItem D:\r2a -Recurse -Filter run_r2a.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_r2a.ps1 -Step run
   powershell -ExecutionPolicy Bypass -File .\run_r2a.ps1 -Step collect
   ```
3. 上传 `D:\r2a\r2a_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-r2a 。
