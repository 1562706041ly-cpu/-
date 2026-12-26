# bl3：三份新设备的 OVANet / DCC 补跑（GPU，216 个运行）

不用下载数据：用 r1 检查时已合并好的 `D:\ab\data\ab_gearm.npz`、`ab_motor.npz`、`ab_hust.npz`。

1. 下载 https://github.com/1562706041ly-cpu/-/tree/code-bl3 解压到 `D:\bl3\`。
2. PowerShell 一行一行：
   ```
   Set-Location (Get-ChildItem D:\bl3 -Recurse -Filter run_bl3.ps1 | Select-Object -First 1).DirectoryName
   powershell -ExecutionPolicy Bypass -File .\run_bl3.ps1 -Step check
   powershell -ExecutionPolicy Bypass -File .\run_bl3.ps1 -Step run
   powershell -ExecutionPolicy Bypass -File .\run_bl3.ps1 -Step collect
   ```
   第一次会先生成 36 个划分文件（约 2–4 分钟，需 2.5 GB 空闲磁盘，放在 `D:\bl3\splits`）。
3. 上传 `D:\bl3\bl3_results.zip` 到 https://github.com/1562706041ly-cpu/-/tree/results-bl3 。
