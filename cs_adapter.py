"""cmp-cs-v1 data adapter: reads one cross-speed split file cs_<combo>_fold<f>.npz (data-cs-v1 layout, float32 original
or float16 delivery copy) and provides what each baseline needs. Only 100 % (source) and 50 % (target) windows exist in
these files; nothing else is read.

Split file keys used: X_src (N,4,2048), y_src, lab_src (bool, labelled source windows), meta_src (pool_index,
installation, class_name, severity, record, column, start), X_tgt, y_tgt, part_tgt (0 = T_adapt, 1 = T_eval), meta_tgt,
known_labels [0 1], unknown_labels [2 3 4], source_domain '100', target_domain '50'.

Order conventions (used by every method and by the evaluator):
  source rows      = file order of X_src
  T_adapt rows     = rows of X_tgt with part_tgt == 0, file order
  T_eval rows      = rows of X_tgt with part_tgt == 1, file order (prediction files follow this order and carry the
                     pool_index of every T_eval window so the evaluator can check the alignment)
"""
import os
from pathlib import Path

import numpy as np

REQUIRED = ('X_src', 'y_src', 'lab_src', 'meta_src', 'X_tgt', 'y_tgt', 'part_tgt', 'meta_tgt', 'known_labels',
            'unknown_labels', 'source_domain', 'target_domain')
META_FIELDS = ('pool_index', 'installation', 'class_name', 'severity', 'record', 'column', 'start')


class CsSplit:
    """Everything of one split, X as float32 (float16 delivery copies are cast with astype(float32))."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem.replace('_f16', '')          # e.g. cs75_C1_folda
        d = np.load(str(path), allow_pickle=False)
        miss = [k for k in REQUIRED if k not in d.files]
        if miss:
            raise KeyError(f'{path}: missing keys {miss}; fields={d.files}')
        if (str(d['source_domain']), str(d['target_domain'])) not in (('3000', '1000'), ('3000', '2000'), ('2000', '1000'),
                                                                        ('2000', '3000'), ('40', '20'), ('40', '70'), ('100', '100')):   # bl3 + k4
            raise ValueError(f'{path}: unexpected domain pair, got {d["source_domain"]} / {d["target_domain"]}')
        self.x_dtype = str(d['X_src'].dtype)
        self.X_src = np.asarray(d['X_src']).astype(np.float32)
        self.y_src = np.asarray(d['y_src'], np.int64).reshape(-1)
        self.lab_src = np.asarray(d['lab_src']).astype(bool).reshape(-1)
        self.meta_src = d['meta_src']
        X_tgt = np.asarray(d['X_tgt']).astype(np.float32)
        y_tgt = np.asarray(d['y_tgt'], np.int64).reshape(-1)
        part = np.asarray(d['part_tgt']).astype(int).reshape(-1)
        self.meta_tgt = d['meta_tgt']
        self.known = [int(k) for k in d['known_labels']]
        self.unknown = [int(k) for k in d['unknown_labels']]
        if self.known != list(range(len(self.known))) or self.unknown != list(range(len(self.known), len(self.known) + len(self.unknown))):
            raise ValueError(f'{path}: labels must be known 0..n-1, unknown n..')            # k4: 4 known + 2 unknown allowed
        if self.X_src.ndim != 3 or self.X_src.shape[1] not in (3, 4, 6) or self.X_src.shape[2] != 2048 \
                or X_tgt.shape[1:] != self.X_src.shape[1:]:                       # bl3: 3 / 4 / 6 channels
            raise ValueError(f'{path}: windows must be (N, C, 2048), C in 3/4/6, got {self.X_src.shape}, {X_tgt.shape}')
        if not set(np.unique(part).tolist()) <= {0, 1}:
            raise ValueError('part_tgt must be 0/1')
        if not np.isin(self.y_src[self.lab_src], self.known).all():
            raise ValueError('a labelled source window is not of a known class')
        if not (np.isfinite(self.X_src).all() and np.isfinite(X_tgt).all()):
            raise ValueError('non-finite window values')
        self.part = part
        self.ad, self.ev = part == 0, part == 1
        self.X_adapt, self.y_adapt = X_tgt[self.ad], y_tgt[self.ad]
        self.X_eval, self.y_eval = X_tgt[self.ev], y_tgt[self.ev]       # y_eval: evaluator / diagnostics only
        self.X_tgt, self.y_tgt = X_tgt, y_tgt
        self.pool_src = np.asarray(self.meta_src['pool_index'], np.int64)
        self.pool_adapt = np.asarray(self.meta_tgt['pool_index'], np.int64)[self.ad]
        self.pool_eval = np.asarray(self.meta_tgt['pool_index'], np.int64)[self.ev]
        self.lab_idx = np.where(self.lab_src)[0].astype(int)

    @property
    def n_src(self):
        return len(self.y_src)

    def summary(self):
        return dict(name=self.name, x_dtype=self.x_dtype, n_src=self.n_src, n_lab=int(self.lab_src.sum()),
                    n_lab_per_class={int(c): int((self.y_src[self.lab_src] == c).sum()) for c in self.known},
                    n_adapt=int(self.ad.sum()), n_eval=int(self.ev.sum()))


# ----------------------------------------------------------------------------- E0' (m2_paderborn_kr_cmp.py)
def _meta_str(m, prefix):
    out = {}
    for f in META_FIELDS:
        v = np.asarray(m[f])
        key = {'record': 'measurement', 'class_name': 'fault_type'}.get(f, f)
        out[f'{prefix}_{key}'] = v.astype(np.int64) if f in ('pool_index', 'severity', 'column', 'start') else v.astype(str)
    # record key '<domain>|<installation>|r<k>' is both the 60 s measurement and the recording key in data-cs-v1
    out[f'{prefix}_recording'] = np.asarray(m['record']).astype(str)
    return out


def write_e0_npz(cs, out_path):
    """Write the split in the layout m2_paderborn_kr.py reads (X_train / y_train / X_val / y_val / val_part and the
    train_* metadata of the da-v2 split files) plus 'train_lab_src' (the labelled source mask used with --lab-key).
    X_val holds ALL target windows; val_part selects T_adapt (0) / T_eval (1), exactly like da-v2.
    No val_* metadata is written: in the cs splits n_train == n_val, so m2_paderborn_kr.py (which sorts 1-D metadata into
    train / val by length) would file val_* arrays as train metadata. Without them the T_adapt rows get the group 'NA'
    (m2_paderborn_kr.py lines 233-236); see register_cmp_v1.md 3.1 for why this does not change E0' behaviour."""
    # float16 delivery copies are written back as float16 (lossless round trip; m2_paderborn_kr.py casts to float32), so the
    # cache file is half the size; the float32 originals stay float32.
    xd = np.float16 if cs.x_dtype == 'float16' else np.float32
    D = dict(X_train=cs.X_src.astype(xd), y_train=cs.y_src, X_val=cs.X_tgt.astype(xd), y_val=cs.y_tgt,
             val_part=cs.part.astype(np.int8),
             train_lab_src=cs.lab_src.astype(bool),
             known_labels=np.array(cs.known, np.int64), unknown_labels=np.array(cs.unknown, np.int64))
    D.update(_meta_str(cs.meta_src, 'train'))
    tmp = str(out_path) + '.tmp.npz'
    np.savez(tmp, **D)
    os.replace(tmp, out_path)
    return out_path


# ----------------------------------------------------------------------------- OVANet (baselines_da1.py, da_common.Bundle)
def ovanet_bundle(cs):
    """da_common.Bundle with the same row conventions as bundle_from_npz: source rows (window-normalised), then T_adapt
    rows; T_eval returned by load_eval() only (window-normalised). meta uses the da-v2 names."""
    import da_common as DC
    meta = {'train_installation': np.asarray(cs.meta_src['installation']).astype(str),
            'train_measurement': np.asarray(cs.meta_src['record']).astype(str),
            'train_recording': np.asarray(cs.meta_src['record']).astype(str)}
    Xe, ye = cs.X_eval, cs.y_eval

    def load_eval():
        return DC.window_norm(Xe), ye

    return DC.Bundle(cs.name, DC.window_norm(cs.X_src), cs.y_src, meta, DC.window_norm(cs.X_adapt), cs.y_adapt,
                     cs.pool_src, cs.pool_adapt, load_eval, cs.known, cs.unknown)


# ----------------------------------------------------------------------------- common prediction file
UNKNOWN_BASE = 100


def write_pred(out_dir, cs, method, seed, final, n_unknown_cat, clu_status, extra=None, secondary=None):
    """pred_cmp.npz: final[i] for T_eval window i = known class label (0 or 1) or UNKNOWN_BASE + j (unknown category j,
    0 <= j < n_unknown_cat). clu_status 'ok' or 'insufficient...' (fewer than k rejected T_adapt windows: unknown
    clustering accuracy is NaN). secondary: optional dict name -> (final, n_unknown_cat, clu_status)."""
    final = np.asarray(final, np.int64).reshape(-1)
    if len(final) != len(cs.y_eval):
        raise ValueError(f'prediction length {len(final)} != n_eval {len(cs.y_eval)}')
    ok = np.isin(final, cs.known) | ((final >= UNKNOWN_BASE) & (final < UNKNOWN_BASE + max(int(n_unknown_cat), 1)))
    if not ok.all():
        raise ValueError(f'invalid prediction values {np.unique(final[~ok])}')
    D = dict(final=final, pool_index_eval=cs.pool_eval, method=np.array(method), split=np.array(cs.name),
             seed=np.array(int(seed)), n_unknown_cat=np.array(int(n_unknown_cat)), clu_status=np.array(str(clu_status)),
             x_dtype=np.array(cs.x_dtype))
    for name, (f2, n2, s2) in (secondary or {}).items():
        D[f'final_{name}'] = np.asarray(f2, np.int64).reshape(-1)
        D[f'n_unknown_cat_{name}'] = np.array(int(n2))
        D[f'clu_status_{name}'] = np.array(str(s2))
    for k, v in (extra or {}).items():
        D[f'extra_{k}'] = np.asarray(v)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, 'pred_cmp.tmp.npz')
    np.savez_compressed(tmp, **D)
    os.replace(tmp, os.path.join(out_dir, 'pred_cmp.npz'))


def raw_to_final(raw, n_known=2, known=(0, 1)):
    """Class-level ids (0..n_known-1 = known centre i, >= n_known = unknown cluster) -> final labels."""
    raw = np.asarray(raw, np.int64)
    return np.where(raw < n_known, np.asarray(known)[np.minimum(raw, n_known - 1)], UNKNOWN_BASE + raw - n_known)
