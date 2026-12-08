# -*- coding: utf-8 -*-
"""
OSCL 复刻 - 数据准备 (CPU 重, 已在 Kiro 沙箱里预先跑完, 本地无需再跑)

CWRU 12k 驱动端, 0 HP, 10 类 (N + B/IR/OR x 007/014/021)
未知类: MFPT OuterRaceFault_1..3 (与论文一致: 评估 CWRU 时用 MFPT 外圈故障作未知类)

每条原始信号: 前 80% -> 训练段, 后 20% -> 测试段 (先切分再分段, 无重叠泄漏)
分段: 长度 1024, 步长 256 (论文未给步长, 这里自定)
三通道: STFT(hann, 64, overlap 32) / CWT(Morlet, 尺度 1..1024) / TDC(32x32), 各自 min-max 后统一缩放到 64x64, uint8 保存

用法:
  python prepare_cwru_oscl.py --cwru raw/cwru --mfpt raw/mfpt --out cwru_oscl_v1.npz
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
from scipy.signal import stft

SEG = 1024
IMG = 64
N_SCALES = 1024

# 类别顺序 (label id)
CWRU_FILES = [
    ("N", "97"),
    ("B007", "118"), ("B014", "185"), ("B021", "222"),
    ("IR007", "105"), ("IR014", "169"), ("IR021", "209"),
    ("OR007", "130"), ("OR014", "197"), ("OR021", "234"),
]
MFPT_FILES = ["OuterRaceFault_1", "OuterRaceFault_2", "OuterRaceFault_3"]


def load_cwru(path, num):
    d = sio.loadmat(os.path.join(path, f"{num}.mat"))
    key = [k for k in d if k.endswith("_DE_time")][0]
    return d[key].ravel().astype(np.float64)


def load_mfpt(path, name):
    b = sio.loadmat(os.path.join(path, f"{name}.mat"))["bearing"][0, 0]
    return b["gs"].ravel().astype(np.float64)


def segment(x, stride):
    n = (len(x) - SEG) // stride + 1
    idx = np.arange(SEG)[None, :] + stride * np.arange(n)[:, None]
    return x[idx]


def minmax_u8(a):
    a = a - a.min()
    m = a.max()
    if m > 0:
        a = a / m
    return np.round(a * 255).astype(np.uint8)


def block_resize(a, out=IMG):
    """面积平均 (下采样) 或最近邻 (上采样) 到 out x out。"""
    h, w = a.shape
    # 先对行
    if h >= out:
        edges = np.linspace(0, h, out + 1).astype(int)
        a = np.stack([a[edges[i]:edges[i + 1]].mean(0) for i in range(out)], 0)
    else:
        a = a[(np.arange(out) * h // out)]
    if w >= out:
        edges = np.linspace(0, w, out + 1).astype(int)
        a = np.stack([a[:, edges[i]:edges[i + 1]].mean(1) for i in range(out)], 1)
    else:
        a = a[:, (np.arange(out) * w // out)]
    return a


# Morlet (pywt 'morl': psi(t)=exp(-t^2/2)cos(5t)) 的频域形式, FFT 卷积实现 CWT
NFFT = 4096
_omega = 2 * np.pi * np.fft.fftfreq(NFFT)
_scales = np.arange(1, N_SCALES + 1, dtype=np.float64)
_sw = _scales[:, None] * _omega[None, :]
_PSI = (np.sqrt(_scales)[:, None] * 0.5 * np.sqrt(2 * np.pi)
        * (np.exp(-0.5 * (_sw - 5.0) ** 2) + np.exp(-0.5 * (_sw + 5.0) ** 2))).astype(np.complex64)
del _sw


def cwt_img(x):
    X = np.fft.fft(x, NFFT).astype(np.complex64)
    W = np.fft.ifft(X[None, :] * _PSI, axis=1)[:, :SEG]
    return block_resize(np.abs(W))


def stft_img(x):
    _, _, Z = stft(x, fs=12000, window="hann", nperseg=64, noverlap=32)
    return block_resize(np.abs(Z))


def tdc_img(x):
    return block_resize(x.reshape(32, 32))  # k1 = j // 32, k2 = j % 32


def to3ch(x):
    return np.stack([minmax_u8(stft_img(x)), minmax_u8(cwt_img(x)), minmax_u8(tdc_img(x))], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwru", default="raw/cwru")
    ap.add_argument("--mfpt", default="raw/mfpt")
    ap.add_argument("--out", default="cwru_oscl_v1.npz")
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--normal_len", type=int, default=122000,
                    help="正常类信号截断长度, 与故障文件长度一致以保持类别均衡")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--unk_train", type=int, default=-1, help="未知类训练样本数, -1 = 与单个已知类相当")
    ap.add_argument("--unk_test", type=int, default=-1, help="未知类测试样本数, -1 = 与单个已知类相当")
    ap.add_argument("--no_raw", action="store_true", help="不保存原始 1024 点片段 (减小文件)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    segs, labels, splits, sources = [], [], [], []
    counts = {}
    for cid, (name, num) in enumerate(CWRU_FILES):
        x = load_cwru(args.cwru, num)
        if name == "N" and args.normal_len > 0:
            x = x[:args.normal_len]
        cut = int(len(x) * 0.8)
        tr, te = segment(x[:cut], args.stride), segment(x[cut:], args.stride)
        for s, sp in ((tr, 0), (te, 1)):
            segs.append(s); labels += [cid] * len(s); splits += [sp] * len(s); sources += [num] * len(s)
        counts[name] = (len(tr), len(te))

    # 未知类: 数量与单个已知类相当 (论文未给, 这里自定)
    n_tr_known = args.unk_train if args.unk_train > 0 else int(np.median([v[0] for v in counts.values()]))
    n_te_known = args.unk_test if args.unk_test > 0 else int(np.median([v[1] for v in counts.values()]))
    utr, ute = [], []
    for name in MFPT_FILES:
        x = load_mfpt(args.mfpt, name)
        cut = int(len(x) * 0.8)
        utr.append(segment(x[:cut], args.stride)); ute.append(segment(x[cut:], args.stride))
    utr, ute = np.concatenate(utr), np.concatenate(ute)
    utr = utr[np.sort(rng.choice(len(utr), n_tr_known, replace=False))]
    ute = ute[np.sort(rng.choice(len(ute), n_te_known, replace=False))]
    for s, sp in ((utr, 0), (ute, 1)):
        segs.append(s); labels += [10] * len(s); splits += [sp] * len(s); sources += ["MFPT_OR"] * len(s)
    counts["UNK(MFPT_OR)"] = (len(utr), len(ute))

    segs = np.concatenate(segs)
    print("segments:", segs.shape, counts, flush=True)
    with Pool(args.workers) as p:
        imgs = np.stack(p.map(to3ch, list(segs), chunksize=32))
    print("images:", imgs.shape, imgs.dtype, flush=True)

    extra = {} if args.no_raw else {"raw": segs.astype(np.float32)}
    np.savez_compressed(
        args.out, x=imgs, y=np.array(labels, np.int64), split=np.array(splits, np.int64), **extra
    )
    meta = dict(
        classes=[c for c, _ in CWRU_FILES] + ["UNK"], unknown_label=10,
        counts_train_test=counts, stride=args.stride, seg=SEG, img=IMG,
        channels=["STFT(hann,64,ov32)", "CWT(morlet,scales1..1024)", "TDC(32x32)"],
        split="per-signal first 80% train / last 20% test", normal_len=args.normal_len or "full",
        unknown_source="MFPT OuterRaceFault_1..3 (97656 Hz, 270 lbs), random subsample (seed 0)",
    )
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
