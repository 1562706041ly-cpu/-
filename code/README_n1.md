# N1 本地运行说明（PG-RCL，register-n1）

目录（只用这一个文件夹）：`D:\ab\n1\{data, code, runs, features, logs, results}`

1. 数据：下载 `n1-data-v1` 分支的 ZIP，解压后运行
   `python merge_n1_data.py <解压文件夹> D:\ab\n1\data`，每个文件显示 OK 才继续（共 7 个文件，约 0.5 GB）。
2. 代码：下载 `n1-code-v1` 分支的 ZIP，把里面的文件放到 `D:\ab\n1\code`。
3. 计时作业（2 个，齿轮箱 M G0 种子 0 的 N1-B 和 N1-C）：
   `powershell -ExecutionPolicy Bypass -File D:\ab\n1\code\run_n1.ps1 -Mode timing`
   每个作业结束打印一行 `[done] ... : 秒数 s, lambda ..., max GPU mem ... MB`。把这两行发给我。
4. 全部作业：`powershell -ExecutionPolicy Bypass -File D:\ab\n1\code\run_n1.ps1 -Mode all`。可中断（Ctrl+C），再运行同一命令会跳过已完成的作业。
5. 上传：`D:\ab\n1\runs` 里的全部 json（每个约几十 KB）。features 文件夹先不用上传。

依赖：与之前 r2u 相同（python、torch CUDA、numpy、scipy、scikit-learn）。CPU 线程限制为 4。
