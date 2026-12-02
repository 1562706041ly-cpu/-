# EXPLORATORY diagnosis of E4 (and E2) on REAL splits, CPU, seed 0, placeholder VMD bank (4 FFT bands).
# usage: python diag_etf.py e4 C1 1    -> ../etf/<method>_<C>_f<f>.npz + .json + log on stdout
import sys, os, json, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
os.environ['PUMP_DEVICE'] = 'cpu'
import numpy as np, torch
import da_common as DC
import etf_da
torch.set_num_threads(int(os.environ.get('NT', '2')))
method, c, f = sys.argv[1], sys.argv[2], sys.argv[3]
path = f'/projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_{c}_fold{f}.npz'
M = 4


class FakeBank:
    """Placeholder VMD bank (as .work/diag-b1/diag.py): FFT band split of each z-scored pool window into M bands."""
    sha256 = 'PLACEHOLDER_FFT_BANDS'
    def __init__(self, d):
        Xs = DC.window_norm(d['X_train']); Xv = DC.window_norm(d['X_val'])
        part = d['val_part'].astype(int)
        X = np.concatenate([Xs, Xv[part == 0]])           # T_eval rows are never put in the bank
        pidx = np.concatenate([d['train_pool_index'], d['val_pool_index'][part == 0]])
        self.map = {int(p): i for i, p in enumerate(pidx)}
        F = np.fft.rfft(X, axis=-1); n = F.shape[-1]; edges = np.linspace(0, n, M + 1).astype(int)
        modes = []
        for m in range(M):
            G = np.zeros_like(F); G[..., edges[m]:edges[m + 1]] = F[..., edges[m]:edges[m + 1]]
            modes.append(np.fft.irfft(G, n=X.shape[-1], axis=-1))
        self.arr = np.stack(modes, 2).astype(np.float16)
    def rows(self, idx):
        return torch.from_numpy(self.arr[[self.map[int(i)] for i in np.asarray(idx)]])


# ---- capture hooks (read-only: they record inputs/outputs, do not change values)
CAP = dict(groups=[], enc=None, head=None)
_orig_assign = DC.assign_groups
def _assign(s_w, arg_w, s_s, arg_s, t_hi, t_lo):
    g = _orig_assign(s_w, arg_w, s_s, arg_s, t_hi, t_lo)
    CAP['groups'].append(dict(s_w=np.asarray(s_w).copy(), s_s=np.asarray(s_s).copy(), arg_w=np.asarray(arg_w).copy(),
                              grp=g.copy(), t_hi=t_hi, t_lo=t_lo))
    return g
DC.assign_groups = _assign
_OrigEnc, _OrigHead = etf_da.SpecEnc, etf_da.ETFHead
class _Enc(_OrigEnc):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); CAP['enc'] = s
class _Head(_OrigHead):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); CAP['head'] = s
etf_da.SpecEnc, etf_da.ETFHead = _Enc, _Head

d = dict(np.load(path))
bank = FakeBank(d) if method in ('e3', 'e4') else None
bundle = DC.bundle_from_npz(path)
cfg = etf_da.EtfConfig(method=method, steps=1500, tau=0.2, gamma=0.05, q_hi=5.0, q_lo=1.0)
t0 = time.time()
res, art = etf_da.run_etf(bundle, cfg, 0, bank, log=print)
print('time', round(time.time() - t0))
lab = np.asarray(art['labeled_idx'])
unl = np.setdiff1d(np.arange(bundle.n_src + bundle.n_adapt), lab)
gidx = np.concatenate([lab, unl])
z_src = etf_da.embed(CAP['enc'], CAP['head'], bundle.X_src)          # all source windows, no augmentation
part = d['val_part'].astype(int)
out = dict(z_src=z_src, y_src=bundle.y_src, lab_src=np.isin(np.arange(bundle.n_src), lab),
           inst_src=bundle.meta['train_installation'], rec_src=bundle.meta['train_recording'],
           z_ad=art['z_adapt'], y_ad=bundle.y_adapt, rec_ad=d['val_recording'][part == 0],
           z_ev=art['z_eval'], y_ev=art['y_eval'], rec_ev=d['val_recording'][part == 1],
           mu=art['mu'], t_hi=art['t_hi'], t_lo=art['t_lo'], cal_scores=art['cal_scores'], gidx=gidx, n_lab=len(lab),
           n_src=bundle.n_src)
for k, v in art['raw_eval'].items():
    out['raw_' + k] = v
for i, g in enumerate(CAP['groups']):
    for k, v in g.items():
        out[f'r{i}_{k}'] = v
out['n_refresh'] = len(CAP['groups'])
os.makedirs(os.path.join(here, '..', 'etf'), exist_ok=True)
np.savez_compressed(os.path.join(here, '..', 'etf', f'{method}_{c}_f{f}.npz'), **out)
json.dump(dict(openset=res['openset']['V'], M2=res['M2_GCD+半监督KMeans']['V'], da_v2={k: v for k, v in res['da_v2'].items()}),
          open(os.path.join(here, '..', 'etf', f'{method}_{c}_f{f}.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('saved')
