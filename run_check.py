# -*- coding: utf-8 -*-
"""严格版 OSCL (论文式 9) 的实现敏感性检查。

复用 runs_paper 的 BYOL 权重, 只跑开集 L=10 seed 0, 依次跑 5 组设定, 最后汇总成一张表。
用法 (在 oscl.py 同一文件夹):
  py -3.11 run_check.py
中断后重跑会跳过已完成的组。结果: runs_check\\summary_check.txt
"""
import csv
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
BACKBONE = os.path.join(here, "runs_paper", "byol_backbone_seed0.pt")
DATA = os.path.join(here, "cwru_oscl_paper_v1.npz")
OUT = os.path.join(here, "runs_check")

VARIANTS = [
    ("A_base_tauq0.5", ["--tau_q", "0.5"], "论文原样 (与 runs_paper 相同, 多了诊断)"),
    ("B_tauq0.3", ["--tau_q", "0.3"], "放宽开集伪标签阈值"),
    ("C_tauq0.7", ["--tau_q", "0.7"], "收紧开集伪标签阈值"),
    ("D_detach_g", ["--detach_g_op"], "Lop 不回传到投影头 g"),
    ("E_ova_ent1", ["--ova_ent", "1.0"], "加 OVA 熵最小化 (OpenMatch)"),
]

COMMON = ["finetune", "--device", "cuda", "--data", DATA, "--backbone", BACKBONE, "--open_fix", "none",
          "--settings", "open", "--labeled", "10", "--seeds", "0"]


def main():
    for p in (BACKBONE, DATA):
        if not os.path.isfile(p):
            raise SystemExit("找不到文件: " + p)
    os.makedirs(OUT, exist_ok=True)
    for i, (name, extra, desc) in enumerate(VARIANTS, 1):
        out = os.path.join(OUT, name)
        if os.path.isfile(os.path.join(out, "results.csv")):
            print(f"[{i}/{len(VARIANTS)}] {name} 已完成, 跳过", flush=True)
            continue
        print(f"\n===== [{i}/{len(VARIANTS)}] {name}: {desc} =====", flush=True)
        cmd = [sys.executable, os.path.join(here, "oscl.py")] + COMMON + extra + ["--out", out]
        r = subprocess.run(cmd, cwd=here)
        if r.returncode != 0:
            raise SystemExit(f"{name} 运行失败 (返回码 {r.returncode})")

    keys = ["open_acc", "open_f1", "open_fpr", "open_known_rejected", "closed_acc",
            "q_fpr", "q_known_rejected", "q_auroc", "q_unk_mean_unknown", "q_unk_mean_known"]
    lines = ["组别 | " + " | ".join(keys)]
    for name, _, desc in VARIANTS:
        f = os.path.join(OUT, name, "results.csv")
        if not os.path.isfile(f):
            continue
        row = list(csv.DictReader(open(f, encoding="utf-8")))[-1]
        lines.append(name + " | " + " | ".join(f"{float(row[k]):.2f}" if row.get(k) else "-" for k in keys))
    lines.append("")
    lines.append("论文 CWRU 开集 L=10: Acc 93.0, F1 86.9, FPR 2.9")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "summary_check.txt"), "w", encoding="utf-8").write(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
