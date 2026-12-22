# ab-gpu：转速不敏感 CNN + 无标签 CNN 权重（GPU 开发运行）

**先确认登记草案 `register_ab_draft.md` 已同意，再运行第 3 步。**

## 1. 下载
- 代码：https://github.com/1562706041ly-cpu/-/tree/code-ab-gpu （Code → Download ZIP），解压到例如 `D:\ab\code\`。
- 数据：https://github.com/1562706041ly-cpu/-/tree/data-ab-gpu （Code → Download ZIP，约 230 MB），解压到 `D:\ab\data_download\`。

## 2. 检查（约 3–5 分钟）
PowerShell 里一行一行运行：
```
Set-Location (Get-ChildItem D:\ab -Recurse -Filter run_ab.ps1 | Select-Object -First 1).DirectoryName
powershell -ExecutionPolicy Bypass -File .\run_ab.ps1 -Parts "D:\ab\data_download" -Step check
```
- 第一次会先合并数据（`D:\ab\data\`，核对 sha256），再做环境检查、8 个 5 步冒烟、4 个臂各 200 步测速。
- 最后几行 `speed base: 0.0xxx s/step -> about x.x min per job` 就是你电脑上每个作业的时间，看到绿色 `check passed` 即可。
- 把 `D:\ab\log_check_ab.txt` 里的 speed 几行发给我，我据此给出准确的总时间。

## 3. 正式运行（288 个作业，可分几次跑）
```
powershell -ExecutionPolicy Bypass -File .\run_ab.ps1 -Parts "D:\ab\data_download" -Step run
```
- 每个作业打印一行：`[k/N] 臂 单元 seed s: 秒数 alpha* … (elapsed … min, left ~… min)`，`left` 就是剩余时间估计。
- 可以随时关掉窗口（Ctrl+C）；再运行同一行会跳过已完成的作业。
- CPU 最多 4 线程、低优先级。别点 PowerShell 窗口内部（标题出现"选择"时按 Esc）。

## 4. 收集与上传
```
powershell -ExecutionPolicy Bypass -File .\run_ab.ps1 -Step collect
```
只上传生成的 `D:\ab\ab_results.zip`（约 1–2 MB）到 https://github.com/1562706041ly-cpu/-/tree/results-ab-gpu 。

## 出问题时
红色 STOP / CHECK FAILED：发 `D:\ab\log_check_ab.txt` 或 `log_run_ab.txt` 的最后 30 行。
