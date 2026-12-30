# N8-C1-D0 本地运行（CPU，约 5–10 分钟，不用 GPU）

放在 `D:\ab\ab1\d0\`（解压后文件夹内有 code、data、register_d0.md）。数据沿用 `D:\ab\ab1\data`（N1 的谱与 units_n1.npz）。
下面命令都请整行复制；路径用正斜杠。先设置：

    $PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
    $D0 = "D:/ab/ab1/d0"
    $EMB = "<N8 表示文件夹>"          # 每个 (单元, 种子) 一个 npz，含源域 / T_adapt / T_eval 三个数组
    $NAME = "{unit}_s{seed}_C.npz"   # 文件名模板，按 N8 实际文件名修改
    $KEYS = "Hs,Ha,He"               # npz 内三个数组的键名，按实际修改
    $env:OMP_NUM_THREADS="4"; $env:MKL_NUM_THREADS="4"

1. 清单（不读标签）：
   & $PY -W ignore "$D0/code/d0_audit.py" --stage manifest --data D:/ab/ab1/data --d0data "$D0/data/units_d0.npz" --emb_dir $EMB --emb_name $NAME --keys $KEYS --out "$D0/out"
   把 `D:\ab\ab1\d0\out\manifest_d0_cnn.json` 上传到本分支（网页 Add file → Upload files），然后告诉我。此后登记冻结。
2. 距离（不读标签）：同一命令，把 `manifest` 换成 `dist`。
3. 评价：同一命令，把 `manifest` 换成 `eval`。
4. 上传 `out` 里的 `d0_dist.json` 和 `d0_eval.json`。我按 `code/sum_d0.py` 汇总。
