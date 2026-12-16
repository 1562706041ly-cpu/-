# MCC5-THU 齿轮箱数据：结构检查（第 0 步，v2）

这个脚本只读每个 CSV 的 `speed`（键相）和 `torque`（扭矩）两列，算出转速、扭矩随时间的变化和其中的稳定段。**振动列完全不读，只记录列名。**

v2 的改动：Mendeley 的 "Download All" 会把数据 zip 再包一层。脚本现在会自动识别：外层 zip 里没有 CSV、只有一个内层 zip 时，先把内层 zip（约 6.9 GB）解出来放在同一文件夹，再检查。`-Zip` 参数直接给文件夹即可。

## 步骤
1. 把本分支下载的文件夹解压，例如放到 `D:\chilunxiang\inspect\`。
2. 确认 D 盘至少还有 **8 GB** 空闲空间（内层 zip 要解出来一次）。
3. 打开 PowerShell，**一行一行**粘贴运行：
   ```
   cd D:\chilunxiang\inspect
   powershell -ExecutionPolicy Bypass -File .\run_inspect_mcc5.ps1 -Zip "D:\chilunxiang"
   ```
4. 结束时应看到绿色的 `finished in ... min`。把 `D:\chilunxiang\inspect\inspect_mcc5.json` 上传到 https://github.com/1562706041ly-cpu/-/tree/results-mcc5-inspect （Add file → Upload files → Commit changes）。

## 预计时间（共约 10–25 分钟）
- 解出内层 zip：6.9 GB 只是复制，不解压 CSV，按硬盘 100–300 MB/s 约 0.5–1.5 分钟；机械硬盘可能 2–5 分钟。
- 校验 sha256：约 1–3 分钟。
- 读 240 个 CSV：每个 76.8 万行，沙箱里同样行数的模拟文件实测 0.5 s / 个，你的电脑加上解压按 1–3 s / 个，约 4–12 分钟。屏幕上每个文件会打印 `[k/240] 文件名 x.xs`，可按此推算剩余时间。
- 只用 1 个 CPU 线程，不用 GPU。

## 注意
- 运行时不要点 PowerShell 窗口内部；标题出现"选择"时按 Esc。
- 出现黄色 `WARNING: sha256 differs` 时先截图给我（说明不是第 2 版或文件不完整）。
- 检查完以后，外层 zip 可以删掉，保留内层 `MCC5-THU gearbox fault diagnosis datasets.zip`，后面提取特征要用它。
