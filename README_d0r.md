# N8-C1-D0R

**状态：已运行完毕（沙箱 CPU，约 5.5 分钟）。结果在 results/。不需要在本地重跑。**

- register_d0r.md：冻结登记（与 register_d0.md 逐字节相同）。
- code/d0r_audit.py：实际运行的三阶段程序（与 code/d0_audit.py 逐字节相同），阶段 manifest → dist → eval。
- code/sum_d0.py：汇总与判定。
- research_status.md、model_provenance.md：进度与模型来源。

如需在本地复核（可选，约 6 分钟，只用 CPU）：

    $PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
    $R = "D:/ab/ab1/d0r"
    & $PY -W ignore "$R/code/d0r_audit.py" --stage manifest --data D:/ab/ab1/data --d0data "$R/data/units_d0.npz" --emb_dir D:/ab/r2u/results --emb_name "{unit}_s{seed}_XU.npz" --keys Zs,Za,Ze --out "$R/out"

再把 manifest 依次换成 dist、eval。运行 dist 前可比较 out/manifest_d0_cnn.json 与本分支的同名文件，sha256 应一致。
