"""cmp-pu-v1 data adapter: one Paderborn split (register_pu_v1.md) with the attribute names of cs_adapter.CsSplit,
so baselines_da1 (OVANet), baselines_cmp2 (DCC) and placlm_port (PLA-CLM) run unchanged.
Files: <data>/pool_pu_f16.npy (N,3,8192) float16, <data>/pool_index.npy, <data>/splits_pu_v1.npz."""
from pathlib import Path
import numpy as np


class PuSplit:
    def __init__(self, data_dir, name):
        d = Path(data_dir)
        self.name = name
        X = np.load(d / 'pool_pu_f16.npy', mmap_mode='r')
        pidx = np.load(d / 'pool_index.npy')
        row = {int(p): i for i, p in enumerate(pidx)}
        s = np.load(d / 'splits_pu_v1.npz', allow_pickle=False)
        y_all = np.asarray(s['y_' + name.split('_')[0]], np.int64)
        src, ta, te = (np.asarray(s[f'{name}_{k}'], np.int64) for k in ('src', 'ta', 'te'))
        lab = np.asarray(s[f'{name}_lab'], bool)
        take = lambda ix: np.asarray(X[[row[int(i)] for i in ix]], np.float32)
        self.x_dtype = 'float16'
        self.X_src, self.y_src, self.lab_src = take(src), y_all[src], lab
        self.X_adapt, self.y_adapt = take(ta), y_all[ta]
        self.X_eval, self.y_eval = take(te), y_all[te]          # y_eval: evaluator / diagnostics only
        self.X_tgt = np.concatenate([self.X_adapt, self.X_eval])
        self.part = np.r_[np.zeros(len(ta), int), np.ones(len(te), int)]
        self.ad, self.ev = self.part == 0, self.part == 1
        self.y_tgt = np.r_[self.y_adapt, self.y_eval]
        self.pool_src, self.pool_adapt, self.pool_eval = src, ta, te
        self.lab_idx = np.where(lab)[0].astype(int)
        self.known, self.unknown = [0, 1], [2, 3]
        bear, meas = s['bearing'], s['meas']
        self.meta_src = {'installation': bear[src].astype(str), 'record': np.char.add(bear[src].astype(str), meas[src].astype(str))}
        assert np.isin(self.y_src[lab], self.known).all() and np.isfinite(self.X_src).all() and np.isfinite(self.X_tgt).all()

    @property
    def n_src(self):
        return len(self.y_src)

    def summary(self):
        return dict(name=self.name, n_src=self.n_src, n_lab=int(self.lab_src.sum()), n_adapt=int(self.ad.sum()),
                    n_eval=int(self.ev.sum()), shape=list(self.X_src.shape[1:]))
