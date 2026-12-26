# r2u：X + U（λ = 30），GPU 144 个作业
全部放在 `D:\ab\r2u` 下，数据用 `D:\ab\data`（已有，不用下载，脚本核对 sha256）。
1. 下载 https://github.com/1562706041ly-cpu/-/tree/code-r2u ，解压到 `D:\ab\r2u\`。
2. PowerShell 一行一行：
   ```
   Set-Location (Get-ChildItem D:\ab\r2u -Recurse -Filter run_r2u.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_r2u.ps1 -Step run
   powershell -ExecutionPolicy Bypass -File .\run_r2u.ps1 -Step collect
   ```
3. 上传 `D:\ab\r2u\r2u_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-r2u 。
