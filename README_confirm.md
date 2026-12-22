# ab-confirm：HUST 传动系统一次性确认（GPU，36 个作业）

1. 下载代码 https://github.com/1562706041ly-cpu/-/tree/code-ab-confirm 解压到 `D:\abc\`；数据 https://github.com/1562706041ly-cpu/-/tree/data-ab-confirm 解压到 `D:\abc\`。
2. PowerShell 一行一行运行：
   ```
   Set-Location (Get-ChildItem D:\abc -Recurse -Filter run_confirm.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_confirm.ps1 -Data "D:\abc" -Step run
   powershell -ExecutionPolicy Bypass -File .\run_confirm.ps1 -Data "D:\abc" -Step collect
   ```
3. 上传 `D:\abc\confirm_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-ab-confirm 。
