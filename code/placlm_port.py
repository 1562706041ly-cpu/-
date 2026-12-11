"""cmp-cs-v2: PLA-CLM (Wang et al. 2025, Reliab. Eng. Syst. Saf. 254:110650, doi 10.1016/j.ress.2024.110650), re-implemented
from the paper (no official code is published). Every choice the paper leaves open is fixed in register_cmp_v2.md 3.4 and
listed in cmp2-work/spec_placlm.md section 10 (A1-A26); the tag [Ann] below names the item.

Network: 1-D ResNet-10 encoder f_e (128-d), momentum encoder f_m (EMA), classifier h = Linear(128, N), softmax(z / T).
Loss  L = L_c + a1 L_cl + a2 L_en + a3 L_bqc + a4 L_iqc   (Eq. 27), a = 1.0 / 0.5 / 0.1 / 0.1 (section 5.2).
Test  per-class 3-sigma rule on the source probabilities (Eq. 29); unknowns then clustered with k = 3 (register 3.5).
Changes for this data: 4 input channels (first convolution in_channels = 4); per-window, per-channel z-score (Eq. 30).
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

from gpu_runtime import DEVICE
import da_common as DC

UNKNOWN_BASE = 100
K_UNK = 3                       # pu-v1: set by the runner


@dataclass
class PlaConfig:
    steps: int = 10000          # section 4: "maximum of 10,000 iterations" [A22: full run, last model]
    bs: int = 128               # section 4: "batch size 256", read as the total of one iteration = 128 source + 128 target
                                # (register 3.4; the paper does not say per domain) [A21]
    T: float = 0.1              # section 5.1: 0.05 or 0.1 [A19]
    eps_ls: float = 0.1         # label smoothing [A19]
    t: float = 0.07             # Eq. 24 text
    a1: float = 1.0
    a2: float = 0.5
    a3: float = 0.1
    a4: float = 0.1
    tau: float = 0.9            # pseudo-label confidence gate [A6]
    queue_len: int = 64         # per-class FIFO length [A13]
    m: float = 0.99             # EMA momentum [A16]
    delta_cos: float = 0.9      # margin: positives capped at cos 0.9, i.e. delta = 0.9 / t [A15]
    db_eps: float = 1.0         # Eq. 23
    rn_sigma: float = 0.05      # augmentations [A18]
    as_lo: float = 0.8
    as_hi: float = 1.2
    do_p: float = 0.1
    sr_p: float = 0.5
    lr: float = 1e-3            # [A20]
    wd: float = 1e-4


# ----------------------------------------------------------------------------- network [A25]
class BasicBlock(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1 = nn.Conv1d(i, o, 3, s, 1, bias=False); self.b1 = nn.BatchNorm1d(o)
        self.c2 = nn.Conv1d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm1d(o)
        self.sc = nn.Sequential() if (s == 1 and i == o) else nn.Sequential(nn.Conv1d(i, o, 1, s, bias=False), nn.BatchNorm1d(o))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.sc(x))


class ResNet10(nn.Module):
    def __init__(self, in_ch=4, dim=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        self.layers = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 128, 2), BasicBlock(128, 256, 2), BasicBlock(256, 512, 2))
        self.fc = nn.Linear(512, dim)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool1d(self.layers(self.stem(x)), 1).flatten(1))


def augment(x, cfg):
    """Eq. 8-11 applied in sequence: random noise, amplitude scaling (one factor per window), dropout, sequence reversal
    (whole window, all channels) with probability sr_p [A18]."""
    B = x.shape[0]
    y = x + cfg.rn_sigma * torch.randn_like(x)
    y = y * (cfg.as_lo + (cfg.as_hi - cfg.as_lo) * torch.rand(B, 1, 1, device=x.device))
    y = y * (torch.rand_like(y) >= cfg.do_p).float()
    rev = torch.rand(B, device=x.device) < cfg.sr_p
    return torch.where(rev[:, None, None], y.flip(-1), y)


class Queues:
    """N + 1 FIFO queues of (feature, kappa); entries are detached [A13]."""

    def __init__(self, n_cls, L, d=128):
        self.f = [torch.zeros(0, d, device=DEVICE) for _ in range(n_cls)]
        self.k = [torch.zeros(0, device=DEVICE) for _ in range(n_cls)]
        self.L = L

    def push(self, c, f, k):
        self.f[c] = torch.cat([self.f[c], f.detach()])[-self.L:]
        self.k[c] = torch.cat([self.k[c], k.detach().reshape(-1)])[-self.L:]

    def filled(self, c):
        return len(self.f[c]) > 0


def kappa(p, N):
    """Eq. 17: 1 - H(p) / log N."""
    return 1.0 + (p * torch.log(p.clamp_min(1e-12))).sum(1) / math.log(N)


def run_placlm(cs, seed, cfg, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    known = list(cs.known)
    N = len(known)
    lab = cs.lab_idx
    XL = torch.tensor(DC.window_norm(cs.X_src[lab]), device=DEVICE)           # Eq. 30 [A24]
    YL = torch.tensor([known.index(int(c)) for c in cs.y_src[lab]], device=DEVICE)
    X_ad = DC.window_norm(cs.X_adapt)
    XT = torch.tensor(X_ad, device=DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 10000)
    fe, h = ResNet10(XL.shape[1]).to(DEVICE), nn.Linear(128, N).to(DEVICE)
    fm = ResNet10(XL.shape[1]).to(DEVICE)
    fm.load_state_dict(fe.state_dict())
    for p_ in fm.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.Adam(list(fe.parameters()) + list(h.parameters()), cfg.lr, weight_decay=cfg.wd)
    Q = Queues(N + 1, cfg.queue_len)
    Ktop = int(math.ceil(cfg.bs / (N + 1)))                                     # [A8]
    delta = cfg.delta_cos / cfg.t
    dir_rng = np.random.default_rng(seed + 20000)
    log(f'[placlm] {cs.name} seed={seed} n_lab={len(YL)} n_adapt={len(XT)} steps={cfg.steps} bs={cfg.bs}+{cfg.bs} '
        f'TopK={Ktop} tau={cfg.tau}')
    t0 = time.time()
    stats = dict(n_ood=0, n_known_pl=0, n_db_removed=0)
    for step in range(cfg.steps):
        fe.train(); h.train(); fm.train()
        bs_idx = torch.randint(0, len(YL), (cfg.bs,), device=DEVICE, generator=g)
        bt_idx = torch.randint(0, len(XT), (cfg.bs,), device=DEVICE, generator=g)
        xs, ys, xt = XL[bs_idx], YL[bs_idx], XT[bt_idx]
        # --- source: L_c with smoothing eps / (N - 1) on the off classes (Eq. 3-4)
        fs = fe(xs)
        logit_s = h(fs) / cfg.T
        y_soft = torch.full((cfg.bs, N), cfg.eps_ls / max(N - 1, 1), device=DEVICE)
        y_soft[torch.arange(cfg.bs), ys] = 1 - cfg.eps_ls
        L_c = -(y_soft * F.log_softmax(logit_s, 1)).sum(1).mean()
        # --- target: f_e features carry the gradients [A2]
        ft = fe(xt)
        ft_aug = fe(augment(xt, cfg))
        L_cl = (1 - F.cosine_similarity(ft, ft_aug, dim=1)).mean()             # Eq. 7 [A3]
        zn = F.normalize(ft, dim=1)
        s = (zn @ zn.t()).clamp(1e-6, 1.0)                                      # Eq. 12 [A4]
        off = ~torch.eye(cfg.bs, dtype=torch.bool, device=DEVICE)
        L_en = (s * torch.log(s))[off].mean()
        # --- pseudo-labels from the momentum encoder (no gradient) [A2]
        with torch.no_grad():
            fmt = fm(xt)
            pt = F.softmax(h(fmt) / cfg.T, 1)
            kap = kappa(pt, N)
            yhat = pt.argmax(1)
            mz = F.normalize(fmt, dim=1)
        lab_t = torch.full((cfg.bs,), -1, dtype=torch.long, device=DEVICE)
        if all(Q.filled(c) for c in range(N)):                                  # [A26]
            with torch.no_grad():
                I_d = torch.stack([(mz @ F.normalize(Q.f[c], dim=1).t()).mean(1) for c in range(N)], 1).max(1).values  # Eq. 18 [A9]
                I_p = pt.max(1).values                                          # Eq. 19
                I_h = (pt * torch.log(pt.clamp_min(1e-12))).sum(1)              # Eq. 20
                sets = [set(torch.argsort(I)[:Ktop].tolist()) for I in (I_d, I_p, I_h)]
                ood = sorted(sets[0] & sets[1] & sets[2])                       # Eq. 21 [A7]
            if ood:
                lab_t[ood] = N
            rest = torch.ones(cfg.bs, dtype=torch.bool, device=DEVICE)
            if ood:
                rest[ood] = False
            for c in range(N):                                                  # tau gate, then DBSCAN screening (Eq. 22-23)
                cand = torch.where(rest & (yhat == c) & (pt.max(1).values > cfg.tau))[0]
                if len(cand) == 0:
                    continue
                if len(cand) >= 4:                                              # [A10]
                    ms = max(2, int(math.ceil(len(cand) / 2)))
                    dl = DBSCAN(eps=cfg.db_eps, min_samples=ms).fit(mz[cand].double().cpu().numpy()).labels_
                    keep = cand[torch.as_tensor(dl != -1, device=DEVICE)]
                    stats['n_db_removed'] += int((dl == -1).sum())
                else:
                    keep = cand
                lab_t[keep] = c
            stats['n_ood'] += len(ood)
            stats['n_known_pl'] += int(((lab_t >= 0) & (lab_t < N)).sum())
        # --- queue losses (queue before this iteration's enqueue) [A14, A15]
        L_bqc = torch.zeros((), device=DEVICE)
        L_iqc = torch.zeros((), device=DEVICE)
        filled = [c for c in range(N + 1) if Q.filled(c)]
        sel = torch.where(lab_t >= 0)[0]
        if len(filled) >= 2 and len(sel):
            qm = torch.stack([F.normalize(Q.f[c], dim=1).mean(0) for c in filled])
            qk = torch.stack([Q.k[c].mean() for c in filled])
            pos_ok = torch.tensor([int(lab_t[i]) in filled for i in sel.tolist()], device=DEVICE)
            sel = sel[pos_ok]
            if len(sel):
                cosq = F.normalize(ft[sel], dim=1) @ F.normalize(qm, dim=1).t()
                logits = kap[sel][:, None] * qk[None, :] * cosq / cfg.t         # Eq. 24-25
                tgt = torch.as_tensor([filled.index(int(lab_t[i])) for i in sel.tolist()], device=DEVICE)
                L_bqc = F.cross_entropy(logits, tgt)
        # current-batch prototypes (with gradient) for L_iqc and the enqueue [A5, A11, A12, A14 option a]
        new_f, new_k, new_c = [], [], []
        for c in torch.unique(ys).tolist():                                    # source prototypes, Dirichlet weights, kappa 1 (Eq. 13)
            m_ = ys == c
            w = torch.as_tensor(dir_rng.dirichlet(np.ones(int(m_.sum()))), dtype=torch.float32, device=DEVICE)
            new_f.append((w[:, None] * fs[m_]).sum(0)); new_k.append(torch.ones((), device=DEVICE)); new_c.append(c)
        for c in range(N + 1):                                                  # target prototypes (Eq. 16) from f_m features
            m_ = lab_t == c
            if m_.any():
                new_f.append(fmt[m_].mean(0)); new_k.append(kap[m_].mean()); new_c.append(c)
        if len(new_f) and sum(len(Q.f[c]) for c in range(N + 1)) > 0:
            Fq = torch.cat([torch.cat([Q.f[c] for c in range(N + 1)]), torch.stack(new_f)])
            Kq = torch.cat([torch.cat([Q.k[c] for c in range(N + 1)]), torch.stack(new_k)])
            Cq = torch.cat([torch.cat([torch.full((len(Q.f[c]),), c, device=DEVICE) for c in range(N + 1)]),
                            torch.as_tensor(new_c, device=DEVICE)])
            Fn = F.normalize(Fq, dim=1)
            sim = Kq[:, None] * Kq[None, :] * (Fn @ Fn.t()) / cfg.t            # sim* / t
            n = len(Cq)
            eye = torch.eye(n, dtype=torch.bool, device=DEVICE)
            pos = (Cq[:, None] == Cq[None, :]) & ~eye
            lg = torch.where(pos, torch.clamp(sim, max=delta), sim).masked_fill(eye, float('-inf'))
            logp = lg - torch.logsumexp(lg, 1, keepdim=True)
            v = pos.sum(1) > 0
            if v.any():
                L_iqc = -((logp.masked_fill(~pos, 0)).sum(1)[v] / pos.sum(1)[v]).mean()   # Eq. 26
        loss = L_c + cfg.a1 * L_cl + cfg.a2 * L_en + cfg.a3 * L_bqc + cfg.a4 * L_iqc
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}')
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():                                                   # Eq. 28 (direction as in the text) [A16]
            for pm, pe in zip(fm.parameters(), fe.parameters()):
                pm.mul_(cfg.m).add_(pe.detach(), alpha=1 - cfg.m)
            for bm, be in zip(fm.buffers(), fe.buffers()):
                bm.copy_(be)
        for f_, k_, c_ in zip(new_f, new_k, new_c):                             # enqueue (detached)
            Q.push(int(c_), f_[None], k_)
        if (step + 1) % 500 == 0 or step + 1 == cfg.steps:
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss):.4f} Lc={float(L_c):.4f} Lcl={float(L_cl):.4f} '
                f'Len={float(L_en):.4f} Lbqc={float(L_bqc):.4f} Liqc={float(L_iqc):.4f} '
                f'q={[len(q) for q in Q.f]} ood={stats["n_ood"]} pl={stats["n_known_pl"]} ({time.time() - t0:.0f}s)')

    # --- test (Eq. 29): tau_c = mu(p_c^s) - 3 sigma(p_c^s) on the labelled source windows of class c [A17]
    fe.eval(); h.eval()

    @torch.no_grad()
    def infer(X):
        F_, P_ = [], []
        for i in range(0, len(X), 256):
            f = fe(torch.as_tensor(X[i:i + 256], dtype=torch.float32, device=DEVICE))
            F_.append(f.double().cpu()); P_.append(F.softmax(h(f) / cfg.T, 1).double().cpu())
        return torch.cat(F_).numpy(), torch.cat(P_).numpy()

    _, P_l = infer(XL.cpu().numpy())
    yl = YL.cpu().numpy()
    tau_c = np.array([P_l[yl == c, c].mean() - 3 * P_l[yl == c, c].std() for c in range(N)])
    F_ad, P_ad = infer(X_ad)
    F_ev, P_ev = infer(DC.window_norm(cs.X_eval))
    for a in (F_ad, F_ev, P_ad, P_ev):
        if not np.isfinite(a).all():
            raise FloatingPointError('non-finite PLA-CLM output')
    rej = lambda P: P[np.arange(len(P)), P.argmax(1)] < tau_c[P.argmax(1)]
    rej_ad, rej_ev = rej(P_ad), rej(P_ev)
    lab_k, info = DC.kmeans_unknown(F_ad[rej_ad], F_ev[rej_ev], k=K_UNK, seed=seed)
    final = np.asarray(known)[P_ev.argmax(1)].astype(np.int64)
    final[rej_ev] = UNKNOWN_BASE + lab_k
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()), steps=cfg.steps,
                 tau_c=str(np.round(tau_c, 4).tolist()), n_ood_total=stats['n_ood'], n_known_pl_total=stats['n_known_pl'],
                 n_dbscan_removed=stats['n_db_removed'])
    return final, K_UNK, info['status'], extra, None
