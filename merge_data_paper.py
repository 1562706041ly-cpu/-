# -*- coding: utf-8 -*-
"""合并 cwru_oscl_paper_v1.npz.part* -> cwru_oscl_paper_v1.npz 并校验 sha256。
用法: py -3.11 merge_data_paper.py   (在本文件夹内运行)
"""
import glob
import hashlib
import os

NAME = "cwru_oscl_paper_v1.npz"
SHA256 = "2cd66eea94a2b545c5387abf0405bda98519525f1273ff3dbaf71ab3170a6d46"

here = os.path.dirname(os.path.abspath(__file__))
parts = sorted(glob.glob(os.path.join(here, NAME + ".part*")))
if not parts:
    raise SystemExit("没找到分卷文件 " + NAME + ".part*")
out = os.path.join(here, NAME)
h = hashlib.sha256()
with open(out, "wb") as f:
    for p in parts:
        b = open(p, "rb").read()
        h.update(b)
        f.write(b)
        print("合并", os.path.basename(p), len(b), "bytes")
if h.hexdigest() != SHA256:
    raise SystemExit("sha256 不一致, 文件可能下载不完整: " + h.hexdigest())
print("OK ->", out, "sha256 校验通过")
