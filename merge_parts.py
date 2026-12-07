# -*- coding: utf-8 -*-
"""把 resnet50-0676ba61.pth.part* 合并成 resnet50-0676ba61.pth 并校验 sha256。
用法: python merge_parts.py   (在本文件夹内运行)
"""
import glob
import hashlib
import os

NAME = "resnet50-0676ba61.pth"
SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"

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
