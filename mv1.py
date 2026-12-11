# -*- coding: utf-8 -*-
"""方法 v1 (冻结版, K=10 OT + 未知簇合并) 作用在任意窗口特征矩阵上。

只读 import v33.py / v34.py, 不改动它们。输入特征按 v33.load 的同一规则处理:
源域、T_adapt 各自按本域统计量标准化 (T_eval 用 T_adapt 的统计量), 再 deshift + L2 归一化。
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/feat-cs-v1')
sys.path.insert(0, '/projects/sandbox/v33-cs')
sys.path.insert(0, '/projects/sandbox/v34-cs')
import numpy as np                        # noqa: E402
import v33                                # noqa: E402
import v34                                # noqa: E402

SPLIT_DIR = '/projects/sandbox/data-cs-v1/splits'
SPL = v33.SPL


def split_meta(sp):
    s = np.load(f'{SPLIT_DIR}/cs_{sp}.npz')
    part = s['part_tgt']
    return dict(ys=s['y_src'], lab=s['lab_src'], ya=s['y_tgt'][part == 0], ye=s['y_tgt'][part == 1],
                inst_s=s['meta_src']['installation'], part=part,
                known=[int(k) for k in s['known_labels']], unknown=[int(k) for k in s['unknown_labels']])


def standardize(Fs, Fa, Fe):
    ms_, ss_ = Fs.mean(0), Fs.std(0); ss_[ss_ == 0] = 1
    ma_, sa_ = Fa.mean(0), Fa.std(0); sa_[sa_ == 0] = 1
    return (Fs - ms_) / ss_, (Fa - ma_) / sa_, (Fe - ma_) / sa_


def run(sp, seed, Fs, Ft, K=10):
    """Fs: 源域全部窗口特征 (按 split 文件顺序); Ft: 目标域全部窗口特征 (按 split 文件顺序)。
    返回 T_eval 上的 OT 结果 (= 方法 v1) 及几个诊断量。"""
    m = split_meta(sp)
    part = m['part']
    Xs, Xa, Xe = standardize(np.asarray(Fs, np.float64), np.asarray(Ft[part == 0], np.float64),
                             np.asarray(Ft[part == 1], np.float64))
    d = dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=m['ys'], lab=m['lab'], ya=m['ya'], ye=m['ye'], inst_s=m['inst_s'],
             known=m['known'], unknown=m['unknown'])
    Ss, Sa, Se = v33.deshift(Xs, Xa, Xe)
    rho, _ = v34.rho_source(Ss, d, seed)
    r = v34.run_K(Ss, Sa, Se, d, K, seed, rho)
    return dict(OT=r['OT']['eval'], purity=r['purity'], cdec=r['OT']['cdec'], rho=rho)
