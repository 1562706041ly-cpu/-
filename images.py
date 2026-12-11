# -*- coding: utf-8 -*-
"""每个窗口生成 3×64×64 的阶次谱 / 包络阶次谱 / 低阶阶次谱图像 (见 decisions_prerun.md)。
输出 img_<split>.npz: src (Ns,3,64,64) uint8, tgt (Nt,3,64,64) uint8, 窗口顺序与划分文件相同。"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 20000.0
N = 2048
SPLIT_DIR = '/projects/sandbox/data-cs-v1/splits'
SPEED = '/projects/sandbox/cs/speed_cs_v1.json'
NB = 64
SUB = 16
ROWS = 16
DR = 60.0

FREQ = np.fft.rfftfreq(N, 1 / FS)
HANN = np.hanning(N)
SOS = butter(4, [1000, 9000], btype='bandpass', fs=FS, output='sos')


def edges_log(lo, hi):
    return np.geomspace(lo, hi, NB + 1)


def edges_lin(lo, hi):
    return np.linspace(lo, hi, NB + 1)


E_R, E_G, E_B = edges_log(0.5, 400.0), edges_lin(0.25, 20.25), edges_lin(0.25, 16.25)


def binned(power, fr, edges):
    """每格内平均功率: 每格取 SUB 个等距子点 (在阶次轴上), 对功率谱线性插值后平均。"""
    t = (np.arange(SUB) + 0.5) / SUB
    pts = edges[:-1, None] + (edges[1:] - edges[:-1])[:, None] * t[None, :]   # (NB, SUB) 阶次
    f = pts * fr
    v = np.interp(f.ravel(), FREQ, power, left=power[0], right=power[-1]).reshape(NB, SUB)
    return v.mean(1)


def to_db(rows):
    db = 10 * np.log10(np.maximum(rows, 1e-20))
    db = np.clip(db - db.max(), -DR, 0)
    return (db + DR) / DR


def window_image(x, fr):
    """x: (4, 2048) float32, fr: Hz -> (3, 64, 64) uint8"""
    R, G, B = [], [], []
    for c in range(4):
        s = x[c].astype(np.float64)
        s = s - s.mean()
        P = np.abs(np.fft.rfft(s * HANN)) ** 2
        env = np.abs(hilbert(sosfiltfilt(SOS, s)))
        env = env - env.mean()
        Pe = np.abs(np.fft.rfft(env * HANN)) ** 2
        R.append(binned(P, fr, E_R)); G.append(binned(Pe, fr, E_G)); B.append(binned(P, fr, E_B))
    out = []
    for ch in (R, G, B):
        img = to_db(np.stack(ch))                      # (4, 64), 每个颜色通道整图归一化
        out.append(np.repeat(img, ROWS, axis=0))        # (64, 64)
    return np.round(np.stack(out) * 255).astype(np.uint8)


def _work(a):
    return window_image(*a)


def build(sp, workers=8):
    s = np.load(f'{SPLIT_DIR}/cs_{sp}.npz')
    sp_rec = json.load(open(SPEED))['records']
    out = {}
    for key, Xk, mk in (('src', 'X_src', 'meta_src'), ('tgt', 'X_tgt', 'meta_tgt')):
        X = s[Xk].astype(np.float32)
        fr = np.array([sp_rec[r]['f_r'] for r in s[mk]['record']])
        with Pool(workers) as p:
            out[key] = np.stack(p.map(_work, list(zip(X, fr)), chunksize=32))
        out[f'fr_{key}'] = fr
    np.savez_compressed(f'/projects/sandbox/encv1/img_{sp}.npz', **out)
    return {k: v.shape for k, v in out.items()}


if __name__ == '__main__':
    for sp in (sys.argv[1:] or [f'C{c}_fold{f}' for c in (1, 2, 3) for f in 'ab']):
        print(sp, build(sp), flush=True)
