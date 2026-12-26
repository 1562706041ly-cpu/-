# k4：同工况、4 个已知类的 OVANet / DCC 诊断（GPU，36 个运行）
1. 下载代码 https://github.com/1562706041ly-cpu/-/tree/code-k4 和数据 https://github.com/1562706041ly-cpu/-/tree/data-k4（3 个分卷，约 125 MB），都解压到 `D:\k4\`。
2. PowerShell 一行一行：
   ```
   Set-Location (Get-ChildItem D:\k4 -Recurse -Filter run_k4.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_k4.ps1 -Parts "D:\k4" -Step check
   powershell -ExecutionPolicy Bypass -File .\run_k4.ps1 -Parts "D:\k4" -Step run
   powershell -ExecutionPolicy Bypass -File .\run_k4.ps1 -Step collect
   ```
3. 上传 `D:\k4\k4_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-k4 。
