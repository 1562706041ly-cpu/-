"""v1 data loading and preprocessing from D:/ab/data/ab_{pump,motor,gearm,hust}.npz.
The pool F already holds the kept hand features (log applied). Preprocessing here: per-domain z-score exactly as the
frozen loaders (source stats for Xs; T_adapt stats for Xa and Xe). deshift (per-domain centring + row L2) is applied
in v1_predict. Label isolation: load_inputs never reads '|ya' or '|ye'; only load_eval_labels does."""
import os
import numpy as np

KNOWN, UNKNOWN = [0, 1], [2, 3, 4]
FILES = {'100to': 'ab_pump.npz', '2000to': 'ab_motor.npz', 'g3000': 'ab_gearm.npz', 'h40': 'ab_hust.npz'}


def path_of(folder, unit):
    return os.path.join(folder, next(v for k, v in FILES.items() if unit.startswith(k)))


def list_units(folder, name):
    with np.load(os.path.join(folder, name)) as z:
        return [str(u) for u in z['units']]


def load_inputs(folder, unit, standardize=True, on_read=None):
    with np.load(path_of(folder, unit)) as z:          # npz members are read only when indexed
        F = z['F']
        def g(k):
            if k not in ('s', 'a', 'e', 'ys', 'lab'):
                raise ValueError(f'Unapproved prediction member: {k}')
            if on_read is not None:
                on_read(k)
            return z[f'{unit}|{k}']
        Xs, Xa, Xe = F[g('s')], F[g('a')], F[g('e')]
        ys, lab = g('ys'), g('lab')
    if not standardize:
        return dict(Xs=Xs, Xa=Xa, Xe=Xe, ys=ys, lab=lab, known=KNOWN)
    ms, ss = Xs.mean(0), Xs.std(0); ss[ss == 0] = 1
    ma, sa = Xa.mean(0), Xa.std(0); sa[sa == 0] = 1
    return dict(Xs=(Xs - ms) / ss, Xa=(Xa - ma) / sa, Xe=(Xe - ma) / sa, ys=ys, lab=lab, known=KNOWN)


def load_eval_labels(folder, unit):
    with np.load(path_of(folder, unit)) as z:
        return dict(ya=z[f'{unit}|ya'], ye=z[f'{unit}|ye'])
