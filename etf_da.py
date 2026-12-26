"""E2, E3, E4: fixed-ETF cross-installation methods (A2.1 sections 2 to 5).

Importable library (the runner is m2_da_v2.py). The encoder, the augmentation, the label sampling and the
metric code are the E0 / E0' code: SpecEnc and log_spectrum are copied from m2_paderborn_kr.py (lines 313-336),
balanced_labels and cluster_acc live in da_common.py (copied, with the source line range named there),
vectorized_aug and the Chapter 3 modules come from the unchanged gpu_runtime.py / kr_modules.py.

Leakage rules: T_eval is not used before the final evaluation (its rows are loaded into memory together with X_val by
bundle_from_npz and discarded; they are used only through Bundle.load_eval). yu (true labels of the unlabelled
windows incl. T_adapt) only feeds keys that end in _EVAL_ONLY. No unknown label enters training, thresholds,
k-means fits or hyper-parameter choices. L_unk uses pseudo targets from the assignment, never labels.
"""
import copy
import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# CPU threads: limited, read from the environment (the PS scripts set OMP/MKL/OPENBLAS/NUMEXPR to 2)
torch.set_num_threads(max(1, min(2, int(os.environ.get('OMP_NUM_THREADS', '2')))))

from gpu_runtime import DEVICE, vectorized_aug
import kr_modules as KR
import da_common as DC

WEAK_P = dict(shift=64, scale=0.05, noise=0.02, mask=0.0)          # m2_paderborn_kr.py line 164
STRONG_P = dict(shift=256, scale=0.2, noise=0.1, mask=0.10)        # `p` of the original training loop
BS, N_LAB_BS = 128, 32


# ----------------------------------------------------------------------------- encoder (copied from m2_paderborn_kr.py 313-336)
def block(i, o, k, s=1): return nn.Sequential(nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))


def log_spectrum(x):
    """(B, C, L) waveform -> (B, C, L//2+1) log magnitude spectrum (periodic Hann window). Works for torch tensors."""
    w = torch.hann_window(x.shape[-1], periodic=True, device=x.device, dtype=x.dtype)
    return torch.log(torch.fft.rfft(x * w).abs() + 1e-6)


class SpecEnc(nn.Module):
    """v19 frequency-domain encoder (same as E0): waveform in, fixed-statistics log spectrum inside, 1-D CNN, 64-d out."""
    def __init__(s, in_ch, mu, sd):
        super().__init__()
        s.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32)); s.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
        s.f = nn.Sequential(block(in_ch, 32, 15, 2), block(32, 64, 5), block(64, 64, 3), block(64, 64, 3), nn.AdaptiveAvgPool1d(1), nn.Flatten())
    def forward(s, x): return s.f((log_spectrum(x) - s.mu) / s.sd)


def spec_stats(X):
    """Per-channel, per-bin statistics of the log spectrum of the pool windows (source + T_adapt, no T_eval),
    as in m2_paderborn_kr.py lines 420-427."""
    with torch.no_grad():
        S = torch.cat([log_spectrum(torch.as_tensor(X[i:i + 512])) for i in range(0, len(X), 512)])
    return S.mean(0, keepdim=True).numpy(), np.maximum(S.std(0, keepdim=True).numpy(), 1e-3)


# ----------------------------------------------------------------------------- heads
class ETFHead(nn.Module):
    """Linear(64,d)-ReLU-Linear(d,d), L2-normalised output z; fixed (non-trainable) ETF buffer of K vectors."""
    def __init__(self, K, d=128, etf_seed=0, in_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.register_buffer('etf', torch.as_tensor(DC.make_etf(K, d, etf_seed)))

    def forward(self, f):
        return F.normalize(self.mlp(f), dim=1)

    def logits(self, z, tau):
        return z @ self.etf.T / tau


class Byol(nn.Module):
    """Projector 64-256-128, predictor 128-256-128, EMA target (encoder + projector), independent of the ETF head."""
    def __init__(self, enc, ema=0.99):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 128))
        self.pred = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128))
        self.t_enc, self.t_proj = copy.deepcopy(enc), copy.deepcopy(self.proj)
        for p in list(self.t_enc.parameters()) + list(self.t_proj.parameters()):
            p.requires_grad_(False)
        self.ema = ema

    def loss(self, f_all, x_cat):
        """f_all: online encoder features of [view1; view2] (2B,64); x_cat: the same two views (2B,C,L).
        Mean over the two directions of (2 - 2 cos(pred(online(view_a)), target(view_b)))."""
        B = f_all.shape[0] // 2
        po = F.normalize(self.pred(self.proj(f_all)), dim=1)
        with torch.no_grad():
            pt = F.normalize(self.t_proj(self.t_enc(x_cat)), dim=1)
        l12 = 2 - 2 * (po[:B] * pt[B:]).sum(1)
        l21 = 2 - 2 * (po[B:] * pt[:B]).sum(1)
        return 0.5 * (l12 + l21).mean()

    @torch.no_grad()
    def update_target(self, enc):
        for t, o in zip(list(self.t_enc.parameters()) + list(self.t_proj.parameters()),
                        list(enc.parameters()) + list(self.proj.parameters())):
            t.mul_(self.ema).add_(o.detach(), alpha=1 - self.ema)


def extra_losses(batch_ctx):
    """Hook for additional phase-2 loss terms. Called every phase-2 step with the batch context
    (dict: step, z, logits, groups, labels of the labelled part...). Returns {name: scalar tensor}; the default is
    empty. Nothing is registered here."""
    return {}


# ----------------------------------------------------------------------------- config
@dataclass
class EtfConfig:
    method: str = 'e4'
    steps: int = 1500
    warmup: int = 300
    ramp: int = 200
    refresh_every: int = 100
    tau: float = 0.1
    gamma: float = 0.1
    q_hi: float = 5.0          # percent
    q_lo: float = 1.0          # percent
    d: int = 128
    lr: float = 1e-3
    wd: float = 1e-4
    ema: float = 0.99
    extra_losses: object = None

    @staticmethod
    def smoke(method, n, **kw):
        """Tiny schedule with the same shape (phase 1 = first quarter, ramp = a tenth, refresh every tenth)."""
        n = int(n)
        return EtfConfig(method=method, steps=n, warmup=max(2, n // 4), ramp=max(1, n // 10),
                         refresh_every=max(1, n // 10), **kw)

    def n_classes(self, n_known):
        if self.method not in ('e2', 'e3', 'e4'):
            raise ValueError(f'unknown method {self.method}')
        return n_known + (1 if self.method == 'e3' else 3)

    def refresh_steps(self):
        if self.method == 'e2':
            return []
        return list(range(self.warmup, self.steps, self.refresh_every))


# ----------------------------------------------------------------------------- VMD bank (pool level, CPU float16)
class VmdBank:
    """Pool-level multi-channel bank (N_pool, C, M, L) float16 + json manifest with bank_sha256 (same check as
    m2_paderborn_kr.py lines 262-272). Rows are read per pool index; the T_eval rows are never requested."""
    def __init__(self, path, sha_prefix=None):
        self.path = Path(path)
        mp = self.path.with_suffix('.json')
        if not self.path.exists() or not mp.exists():
            raise FileNotFoundError(f'missing VMD bank or manifest: {self.path}, {mp}')
        self.manifest = json.loads(mp.read_text(encoding='utf-8'))
        self.sha256 = DC.sha256_file(self.path)
        if self.sha256 != self.manifest.get('bank_sha256'):
            raise RuntimeError('VMD bank hash does not match manifest.')
        if sha_prefix and not self.sha256.startswith(sha_prefix.lower()):
            raise RuntimeError(f'VMD bank sha256 {self.sha256[:12]} does not start with the expected {sha_prefix}')
        self.arr = np.load(self.path, mmap_mode='r')
        if self.arr.ndim != 4:
            raise ValueError(f'bad bank shape {self.arr.shape}')

    def close(self):
        """Drop the memory mapping (Windows cannot delete or overwrite a file that is still mapped). rows() copies, so
        no view of the mapping escapes; after close() the bank can no longer be read."""
        self.arr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def rows(self, pool_idx):
        pool_idx = np.asarray(pool_idx, np.int64)
        order = np.argsort(pool_idx, kind='stable')
        out = np.empty((len(pool_idx),) + self.arr.shape[1:], np.float16)
        out[order] = np.asarray(self.arr[pool_idx[order]], np.float16)
        return torch.from_numpy(out)


def prepare_nuisance(modes_lab, x_lab, y_lab, rec):
    """Chapter 3 statistics from the LABELLED known windows only (same arithmetic as m2_paderborn_kr.py 804-833,
    multi-channel branch). modes_lab (n,C,M,L) float32 numpy. Returns mode_scale (C,M) device tensor, tau (C,) and stats."""
    per = [KR.nuisance_mode_stats(modes_lab[:, c], x_lab[:, c], y_lab, rec) for c in range(modes_lab.shape[1])]
    st = {k: np.stack([p[k] for p in per]) for k in ('sigma_rec', 'sigma_cls', 'g')}
    st['tau_lsd'] = np.array([p['tau_lsd'] for p in per], np.float32)
    st['n_pairs'] = per[0]['n_pairs']
    scale = st['sigma_rec'] * st['g']
    return torch.tensor(scale, device=DEVICE), st['tau_lsd'], st


# ----------------------------------------------------------------------------- helpers
def _fork_devices():
    return [DEVICE.index or 0] if DEVICE.type == 'cuda' else []


@contextmanager
def seeded(seed):
    """Run a block with a fixed global RNG state and restore the training RNG afterwards."""
    with torch.random.fork_rng(devices=_fork_devices()):
        torch.manual_seed(int(seed))
        yield


@torch.no_grad()
def embed(enc, head, X, weak=False, bs=256):
    """z = head(enc(x)) (L2-normalised, eval-mode BN) as float64 numpy. weak=True applies WEAK_P first."""
    enc.eval(); head.eval()
    out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=DEVICE)
        if weak:
            x = vectorized_aug(x, WEAK_P)
        out.append(head(enc(x)).double().cpu())
    z = torch.cat(out).numpy()
    if not np.isfinite(z).all():
        raise FloatingPointError('non-finite embedding')
    return z


def _purity(slot, y):
    """Purity of hard slot assignments against true labels (EVALUATION ONLY)."""
    tot = 0
    for k in np.unique(slot):
        tot += np.bincount(y[slot == k]).max()
    return float(tot / max(1, len(slot)))


# ----------------------------------------------------------------------------- phase-2 loss and inference rules
def phase2_beta(step, warmup, ramp):
    """Ramp of the pseudo-label terms: 0 at step == warmup, 1 from step == warmup + ramp on."""
    return float(np.clip((step - warmup) / max(1, ramp), 0.0, 1.0))


def unknown_loss(method, logits, q, w, n_known):
    """L_unk of the windows in the unknown group. e4: weighted soft cross-entropy of the unknown-slot log-probabilities
    (softmax over all K logits, slots n_known..K-1) against the assignment q, mean over windows of w * CE.
    e3: cross-entropy to the single unknown slot n_known."""
    if method == 'e4':
        lp = F.log_softmax(logits, dim=1)[:, n_known:]
        return (w * -(q * lp).sum(1)).mean()
    return F.cross_entropy(logits, torch.full((logits.shape[0],), n_known, dtype=torch.long, device=logits.device))


def compose_phase2_loss(l_src, l_ta, l_unk, l_byol, beta, gamma, extras=()):
    """Phase-2 objective: l_src + beta * (l_ta + l_unk) + gamma * l_byol (+ extra terms of the hook)."""
    loss = l_src + beta * (l_ta + l_unk) + gamma * l_byol
    for v in extras:
        loss = loss + v
    return loss


def is_rejected(s, t_guard):
    """Gate direction: a window is rejected (unknown) when its score s is BELOW t_guard."""
    return np.asarray(s) < t_guard


def infer_base(z, s, t_guard, etf, n_known):
    """Raw labels before the unknown rule: accepted windows get the arg-max known ETF vector, rejected ones -1.
    Returns (raw_base, rejected)."""
    rej = is_rejected(s, t_guard)
    cls = (z @ etf[:n_known].T).argmax(1)
    return np.where(rej, -1, cls), rej


def infer_nearest_slot(z, raw_base, rej, etf, n_known):
    """Rejected windows get n_known + arg-max over the unknown ETF vectors (cluster ids n_known .. K-1)."""
    raw = raw_base.copy()
    if rej.any():
        raw[rej] = n_known + (z[rej] @ etf[n_known:].T).argmax(1)
    return raw


def infer_kmeans(z_adapt_rej, z, raw_base, rej, n_known, seed):
    """Rejected windows get n_known + the k-means label (k = 3, fitted on the rejected T_adapt windows)."""
    raw = raw_base.copy()
    lab_k, info = DC.kmeans_unknown(z_adapt_rej, z[rej], k=3, seed=seed)
    raw[rej] = n_known + lab_k
    return raw, info


# ----------------------------------------------------------------------------- the run
def run_etf(bundle, cfg, seed, vmd=None, log=print):
    """Train one E2/E3/E4 model and evaluate on T_eval. Returns (res, artefacts).
    res follows the results_exp2.json layout of m2_paderborn_kr.py (n_val, n_unlabeled, openset.V,
    'M2_GCD+半监督KMeans'.V) plus a da_v2 block. artefacts holds the training products the leakage tests compare."""
    t0 = time.time()
    method = cfg.method
    known = list(bundle.known)
    n_known = len(known)
    K = cfg.n_classes(n_known)
    n_slots = K - n_known
    needs_vmd = method in ('e3', 'e4')
    if needs_vmd and vmd is None:
        raise ValueError(f'{method} needs the VMD bank (--vmd-bank)')

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # ---- labelled / unlabelled pool (order [labelled, unlabelled]; unlabelled = source rest + T_adapt, as E0')
    N_src, X_all, y_all = bundle.n_src, bundle.X_all, bundle.y_all
    lab = DC.balanced_labels(rng, known, bundle.meta['train_installation'], bundle.meta['train_measurement'], bundle.y_src)
    unl = np.setdiff1d(np.arange(len(X_all)), lab)
    global_idx = np.concatenate([lab, unl])
    n_lab, N = len(lab), len(global_idx)
    yl = y_all[lab]
    yl_idx = np.array([known.index(c) for c in yl])
    yu_EVAL_ONLY = y_all[unl]
    ylt = torch.tensor(yl_idx, dtype=torch.long, device=DEVICE)
    XA = torch.tensor(X_all[global_idx], device=DEVICE)
    cal_groups = bundle.meta[bundle.cal_key][lab]
    log(f'[etf] {bundle.name} method={method} seed={seed} K={K} n_lab={n_lab} n_unl={len(unl)} (adapt {bundle.n_adapt}) '
        f'steps={cfg.steps} tau={cfg.tau} gamma={cfg.gamma} q=({cfg.q_hi},{cfg.q_lo})')

    # ---- VMD modes of the pool (CPU float16), nuisance statistics from the labelled windows only
    vmd_pool, nuis_scale, nuis_tau, nuis_st = None, None, None, None
    if needs_vmd:
        pool_rows = bundle.pool_all
        if pool_rows is None:
            raise ValueError('bundle has no pool indices')
        vm_all = vmd.rows(pool_rows)                                                   # (N_all, C, M, L)
        if vm_all.shape[1] != X_all.shape[1] or vm_all.shape[3] != X_all.shape[2]:
            raise ValueError(f'VMD bank {tuple(vm_all.shape)} does not match windows {X_all.shape}')
        chk = np.linspace(0, N_src - 1, min(64, N_src)).astype(int)                    # source rows only
        rel = float(np.linalg.norm(vm_all[chk].float().sum(2).numpy() - X_all[chk]) / np.linalg.norm(X_all[chk]))
        if rel > 0.1:
            raise RuntimeError(f'VMD bank does not reconstruct the training windows (relative error {rel:.3f})')
        vmd_pool = vm_all[torch.as_tensor(global_idx)].contiguous()
        del vm_all
        rec = bundle.meta[bundle.nuis_key][lab]
        nuis_scale, nuis_tau, nuis_st = prepare_nuisance(vmd_pool[:n_lab].float().numpy(), X_all[lab], yl, rec)
        log(f'[NUISANCE] recon_err={rel:.3f} tau_lsd={np.round(nuis_tau, 3).tolist()} pairs={nuis_st["n_pairs"]}')

    # ---- model
    mu_s, sd_s = spec_stats(X_all)
    enc = SpecEnc(X_all.shape[1], mu_s, sd_s).to(DEVICE)
    head = ETFHead(K, cfg.d, 0).to(DEVICE)
    byol = Byol(enc, cfg.ema).to(DEVICE)
    params = list(enc.parameters()) + list(head.parameters()) + list(byol.proj.parameters()) + list(byol.pred.parameters())
    opt = torch.optim.Adam(params, cfg.lr, weight_decay=cfg.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    batch_rng = torch.Generator(device=DEVICE).manual_seed(seed + 10000)
    vmd_rng = torch.Generator(device=DEVICE).manual_seed(seed + 20000)
    hook = cfg.extra_losses or extra_losses

    # ---- pool state written by the refresh (groups, pseudo classes, soft targets)
    GRP = torch.full((N,), DC.GROUP_UNCERTAIN, dtype=torch.long, device=DEVICE)
    PCLS = torch.zeros(N, dtype=torch.long, device=DEVICE)
    QP = torch.zeros(N, n_slots, device=DEVICE)
    WP = torch.ones(N, device=DEVICE)
    HASQ = torch.zeros(N, dtype=torch.bool, device=DEVICE)
    KAPPA_T = torch.tensor(DC.KAPPA_BY_GROUP, device=DEVICE)
    state = dict(ready=False)
    refresh_log, skipped = [], []
    refresh_at = set(cfg.refresh_steps())
    etf_np = DC.make_etf(K, cfg.d, 0).astype(np.float64)

    def strong_features(positions, grp_codes, gen):
        """Chapter 3 strong view (kappa by group) of pool positions -> z (numpy) and fallback fraction."""
        zs, fb = [], []
        for i in range(0, len(positions), 128):
            ps = positions[i:i + 128]
            x = XA[torch.as_tensor(ps, device=DEVICE)]
            kap = KAPPA_T[torch.as_tensor(grp_codes[i:i + 128], device=DEVICE)]
            modes = vmd_pool[torch.as_tensor(ps)].to(DEVICE).float()
            xs, st = KR.aug_vmd_nuisance(x, modes, kap, nuis_scale, gen, nuis_tau)
            xs = vectorized_aug(xs, STRONG_P)
            with torch.no_grad():
                zs.append(head(enc(xs)).double().cpu())
            fb.append(st['fallback'])
        return torch.cat(zs).numpy(), float(np.mean(fb))

    def refresh(step_done):
        enc.eval(); head.eval()
        seed_r = seed + 30000 + step_done
        with seeded(seed_r):
            zw = embed(enc, head, XA, weak=True)
            mu = DC.class_centers(zw[:n_lab], yl_idx, n_known)
            cal = DC.loio_calibrate(zw[:n_lab], yl_idx, cal_groups, n_known)
            t_hi, t_lo = DC.gate_thresholds(cal['scores'], cfg.q_hi / 100.0, cfg.q_lo / 100.0)
            s_w, arg_w = DC.gate_scores(zw, mu)
            tent = DC.tentative_groups(s_w, t_hi, t_lo)
            gen = torch.Generator(device=DEVICE).manual_seed(seed_r)
            zs, fb = strong_features(np.arange(N), tent, gen)
        s_s, arg_s = DC.gate_scores(zs, mu)
        grp = DC.assign_groups(s_w, arg_w, s_s, arg_s, t_hi, t_lo)
        grp[:n_lab] = DC.GROUP_UNCERTAIN                                  # labelled windows are supervised, not grouped
        demoted = int(((tent[n_lab:] != DC.GROUP_UNCERTAIN) & (grp[n_lab:] == DC.GROUP_UNCERTAIN)).sum())
        rec_ = dict(step=int(step_done), t_hi=t_hi, t_lo=t_lo, n_cal=cal['n_used'], n_cal_excluded=cal['n_excluded'],
                    n_known=int((grp[n_lab:] == DC.GROUP_KNOWN).sum()), n_unknown=int((grp[n_lab:] == DC.GROUP_UNKNOWN).sum()),
                    n_uncertain=int((grp[n_lab:] == DC.GROUP_UNCERTAIN).sum()), n_demoted_by_strong_view=demoted,
                    strong_view_fallback=fb,
                    s_etf_mean_unlabelled=float((zw[n_lab:] @ etf_np[:n_known].T).max(1).mean()))
        # diagnostics with true labels: EVALUATION ONLY, never fed back
        gu = grp[n_lab:]
        rec_['known_group_precision_EVAL_ONLY'] = float(np.isin(yu_EVAL_ONLY[gu == DC.GROUP_KNOWN], known).mean()) if (gu == DC.GROUP_KNOWN).any() else float('nan')
        rec_['unknown_group_precision_EVAL_ONLY'] = float((~np.isin(yu_EVAL_ONLY[gu == DC.GROUP_UNKNOWN], known)).mean()) if (gu == DC.GROUP_UNKNOWN).any() else float('nan')
        q_new = np.zeros((N, n_slots)); w_new = np.ones(N); has = np.zeros(N, bool)
        U = np.where(grp == DC.GROUP_UNKNOWN)[0]
        if method == 'e4':
            if len(U) < DC.ASSIGN_MIN_N:
                rec_['skipped_assign_n'] = int(len(U))
                skipped.append(dict(step=int(step_done), skipped_assign_n=int(len(U))))
            else:
                S = zw[U] @ etf_np[n_known:].T
                r = DC.relaxed_balanced_assign(S)
                q_new[U], w_new[U], has[U] = r['q'], r['w'], True
                hard = r['q'].argmax(1)
                rec_.update(assign_c=r['c'].tolist(), assign_iters=int(r['iters']),
                            assign_hard_counts=np.bincount(hard, minlength=n_slots).tolist(),
                            assign_purity_EVAL_ONLY=_purity(hard, yu_EVAL_ONLY[U - n_lab]))
        elif method == 'e3':
            has[U] = True
            rec_['n_unknown_single_slot'] = int(len(U))
        GRP.copy_(torch.as_tensor(grp, device=DEVICE)); PCLS.copy_(torch.as_tensor(arg_w, device=DEVICE))
        QP.copy_(torch.as_tensor(q_new, dtype=torch.float32, device=DEVICE))
        WP.copy_(torch.as_tensor(w_new, dtype=torch.float32, device=DEVICE)); HASQ.copy_(torch.as_tensor(has, device=DEVICE))
        state['ready'] = True
        refresh_log.append(rec_)
        log('[REFRESH] ' + ' '.join(f'{a}={b:.3f}' if isinstance(b, float) else f'{a}={b}' for a, b in rec_.items()
                                    if not a.endswith('_EVAL_ONLY')))

    # ---- training
    for step in range(cfg.steps):
        enc.train(); head.train(); byol.train()
        bl = torch.randint(0, n_lab, (N_LAB_BS,), device=DEVICE, generator=batch_rng)
        bu = torch.randint(n_lab, N, (BS - N_LAB_BS,), device=DEVICE, generator=batch_rng)
        bpos = torch.cat([bl, bu])
        x = XA[bpos]
        x1, x2 = vectorized_aug(x, STRONG_P), vectorized_aug(x, STRONG_P)
        x_cat = torch.cat([x1, x2])
        f_all = enc(x_cat)
        z_all = head(f_all)
        l_byol = byol.loss(f_all, x_cat)
        l_src = F.cross_entropy(head.logits(z_all[:N_LAB_BS], cfg.tau), ylt[bl])
        phase2 = method != 'e2' and step >= cfg.warmup
        parts = dict(byol=l_byol, src=l_src)
        if not phase2:
            loss = l_byol + l_src
        else:
            if not state['ready']:
                raise RuntimeError('phase 2 started without a refresh')
            beta = phase2_beta(step, cfg.warmup, cfg.ramp)
            grp_b = GRP[bu]
            sel = (grp_b == DC.GROUP_KNOWN) | (grp_b == DC.GROUP_UNKNOWN)
            l_ta = l_unk = torch.zeros((), device=DEVICE)
            if sel.any():
                pos = bu[sel]
                modes = vmd_pool[pos.cpu()].to(DEVICE).float()
                xs, _ = KR.aug_vmd_nuisance(XA[pos], modes, KAPPA_T[GRP[pos]], nuis_scale, vmd_rng, nuis_tau)
                xs = vectorized_aug(xs, STRONG_P)
                lg = head.logits(head(enc(xs)), cfg.tau)
                is_k = GRP[pos] == DC.GROUP_KNOWN
                if is_k.any():
                    l_ta = F.cross_entropy(lg[is_k], PCLS[pos][is_k])
                is_u = (GRP[pos] == DC.GROUP_UNKNOWN) & HASQ[pos]
                if is_u.any():
                    l_unk = unknown_loss(method, lg[is_u], QP[pos][is_u], WP[pos][is_u], n_known)
            extras = hook(dict(step=step, z=z_all, labels=ylt[bl], groups=grp_b, bpos=bpos, pseudo_cls=PCLS, n_known=n_known))
            loss = compose_phase2_loss(l_src, l_ta, l_unk, l_byol, beta, cfg.gamma, list(extras.values()))
            parts.update(ta=l_ta, unk=l_unk, beta=torch.tensor(beta))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}: ' + ', '.join(f'{k}={float(v.detach()):.4g}' for k, v in parts.items()))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); byol.update_target(enc)
        if step + 1 in refresh_at:
            refresh(step + 1)
        if (step + 1) % 300 == 0 or step + 1 == cfg.steps:
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss.detach()):.3f} ' + ' '.join(f'{k}={float(v.detach()):.3f}' for k, v in parts.items()))

    # ------------------------------------------------------------------ final: gate calibration and inference
    X_lab_np = X_all[lab]
    z_lab = embed(enc, head, X_lab_np)                                   # no augmentation
    mu = DC.class_centers(z_lab, yl_idx, n_known)
    cal = DC.loio_calibrate(z_lab, yl_idx, cal_groups, n_known)
    t_hi, t_lo = DC.gate_thresholds(cal['scores'], cfg.q_hi / 100.0, cfg.q_lo / 100.0)
    t_guard = t_hi
    z_ad = embed(enc, head, bundle.X_adapt) if bundle.n_adapt else np.zeros((0, cfg.d))
    s_ad, _ = DC.gate_scores(z_ad, mu) if len(z_ad) else (np.zeros(0), None)
    rej_ad = is_rejected(s_ad, t_guard)

    # T_eval is read here, once.
    X_ev, y_ev = bundle.load_eval()
    z_ev = embed(enc, head, X_ev)
    s_ev, _ = DC.gate_scores(z_ev, mu)
    raw_base, rej_ev = infer_base(z_ev, s_ev, t_guard, etf_np, n_known)       # arg-max over the known ETF vectors

    def rule_nearest():
        return infer_nearest_slot(z_ev, raw_base, rej_ev, etf_np, n_known), dict(status='ok')

    def rule_kmeans():
        return infer_kmeans(z_ad[rej_ad], z_ev, raw_base, rej_ev, n_known, seed)

    rules = {'rule_nearest_slot': rule_nearest, 'rule_kmeans': rule_kmeans}
    main_rule = 'rule_nearest_slot' if method == 'e4' else 'rule_kmeans'
    sec_rule = {'e4': 'rule_kmeans', 'e2': 'rule_nearest_slot', 'e3': None}[method]
    out = {}
    for name in [main_rule] + ([sec_rule] if sec_rule else []):
        raw, info = rules[name]()
        op, m2 = DC.evaluate_clusters(KR, y_ev, raw, known)
        if info['status'] != 'ok':
            m2.update(all=float('nan'), new=float('nan'), nmi=float('nan'))
        info = {k: v for k, v in info.items() if k != 'centers'} | ({'centers': info['centers']} if info.get('centers') is not None else {})
        out[name] = dict(openset=op, M2=m2, info=info, raw=raw)
    op_main, m2_main = out[main_rule]['openset'], out[main_rule]['M2']

    res = dict(n_labeled=int(n_lab), n_unlabeled=int(len(unl)), n_val=int(len(y_ev)), labeled_idx=lab.tolist(),
               args=dict(asdict(cfg) | dict(extra_losses=None), seed=seed),
               da_v1=dict(eval_part=bundle.eval_part, use_adapt=True, n_source=int(N_src), n_adapt_appended=int(bundle.n_adapt),
                          n_eval=int(len(y_ev))))
    res['M2_GCD+半监督KMeans'] = dict(V=m2_main)
    res['openset'] = dict(V=op_main)
    res['da_v2'] = dict(
        method=method, main_rule=main_rule, secondary_rule=sec_rule,
        hparams=dict(tau=cfg.tau, gamma=cfg.gamma, q_hi=cfg.q_hi, q_lo=cfg.q_lo),
        schedule=dict(steps=cfg.steps, warmup=cfg.warmup, ramp=cfg.ramp, refresh_every=cfg.refresh_every, refresh_steps=sorted(refresh_at)),
        thresholds=dict(t_hi=t_hi, t_lo=t_lo, t_guard=t_guard, n_cal=cal['n_used'], n_cal_excluded=cal['n_excluded'], cal_key=bundle.cal_key),
        n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()),
        refresh_log=refresh_log, skipped_assign=skipped,
        s_etf_eval_mean=float((z_ev @ etf_np[:n_known].T).max(1).mean()),
        vmd_bank_sha256=None if vmd is None else vmd.sha256, wall_seconds=float(time.time() - t0))
    for name in out:
        res['da_v2'][name] = dict(openset=out[name]['openset'], M2=out[name]['M2'], info=out[name]['info'])
    art = dict(z_adapt=z_ad, t_hi=t_hi, t_lo=t_lo, t_guard=t_guard, refresh_log=refresh_log, labeled_idx=lab,
               z_lab=z_lab, mu=mu, cal_scores=cal['scores'],
               kmeans_centers=out.get('rule_kmeans', {}).get('info', {}).get('centers'),
               raw_eval={k: v['raw'] for k, v in out.items()}, y_eval=y_ev, z_eval=z_ev)
    log(f'[RESULT] {method} H={op_main["H"]:.4f} known_acc={op_main["known_acc"]:.4f} unk_recall={op_main["unk_recall"]:.4f} '
        f'n_rejected={int(rej_ev.sum())}/{len(y_ev)} ({time.time() - t0:.0f}s)')
    return res, art
