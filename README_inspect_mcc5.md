# MCC5-THU 齿轮箱数据：结构检查（第 0 步）

**为什么要你在本地跑：** 沙箱访问 Mendeley 的下载链接会被 Cloudflare 的人机验证拦住（HTTP 403），只能由你在浏览器里下载。数据有 6.9 GB，也没法通过浏览器上传回来，所以从这一步开始，读原始数据的工作都在你电脑上做，只把很小的结果文件传给我。

**这个脚本做什么：** 只读每个 CSV 里的 `speed`（键相）和 `torque`（扭矩）两列，算出每个文件的转速、扭矩随时间的变化，以及其中的稳定段。**振动列完全不读，只记录列名**，所以不会看到任何故障信号，也不影响后面的登记。

## 步骤
1. 浏览器打开 https://data.mendeley.com/datasets/p92gj2732w/2 ，点 **Download All**（约 6.9 GB，**必须是第 2 版**；第 1 版扭矩符号有错）。下载后**不要解压**，放到例如 `D:\MCC5\`。
2. 把本分支下载的文件夹解压，例如放到 `D:\MCC5\inspect\`。
3. 打开 PowerShell，**一行一行**粘贴运行（按你下载的实际文件名修改路径）：
   ```
   cd D:\MCC5\inspect
   powershell -ExecutionPolicy Bypass -File .\run_inspect_mcc5.ps1 -Zip "D:\MCC5\MCC5-THU gearbox fault diagnosis datasets.zip"
   ```
4. 结束时应看到绿色的 `finished in ... min`。把同一文件夹里的 `inspect_mcc5.json`（预计 1–2 MB）上传到分支 `results-mcc5-inspect`：浏览器打开 https://github.com/1562706041ly-cpu/-/tree/results-mcc5-inspect → Add file → Upload files → Commit changes。

## 预计时间
- 下载：取决于网速，按 5 MB/s 约 25 分钟，按 1 MB/s 约 2 小时。
- 脚本：先校验 zip 的 sha256（约 1–3 分钟），再逐个读 240 个 CSV。每个 CSV 是 60 s × 12.8 kHz = 76.8 万行；在沙箱里用同样行数的模拟文件实测 0.5 s / 个，你的电脑加上解压按 1–3 s / 个估计，240 个约 4–12 分钟。总计约 5–15 分钟。屏幕上每个文件会打印 `[k/240] 文件名 x.xs`，可以按这个速度自己推算剩余时间。
- 只用 1 个 CPU 线程，不用 GPU，不会让电脑卡。

## 需要的环境
你跑基线时用的 Python 3.11 + numpy 即可，不需要 pandas。

## 注意
- 运行时不要点 PowerShell 窗口内部（"选择"模式会暂停）；如果标题出现"选择"，按 Esc。
- 如果出现黄色 `WARNING: sha256 differs`，说明下载的不是第 2 版或文件不完整，先截图给我。
