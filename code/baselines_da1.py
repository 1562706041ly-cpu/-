"""Baselines TRAILER, NCDLR and OVANet ported to the 1-D spectrum encoder and the cross-installation setting (A2 sections 3 to 6,
official-code check in A2.1 section 6). File name kept as baselines_da1.py (the FEAT-002 interface calls it).

Common to the three baselines (A2 section 3): the E0 encoder SpecEnc (64-d), the E4 ETF head module (Linear 64-128, ReLU, Linear 128-128,
L2) for TRAILER and NCDLR, the same labelled sample (da_common.balanced_labels), the same unlabelled pool (source rest + T_adapt),
batch 128 = 32 labelled + 96 unlabelled, Adam 1e-3 / wd 1e-4 / cosine over the whole run, weak view WEAK_P, strong view `p` (STRONG_P),
1500 steps, batch generator seed + 10000. No Chapter 3 module and no VMD bank. T_eval is read once, in the final evaluation.
yu (true labels of the unlabelled windows) only feeds keys that end in _EVAL_ONLY. Any nan/inf in a loss or an embedding raises
FloatingPointError (a technical failure of the run, never swallowed).

Every number below that comes from an official code base names the file it was checked against:
  TRAILER  github.com/Justherozen/TRAILER  d8b0d8932a90a56f22d7aef874b360e8d7ae75a1
  NCDLR    github.com/kleinzcy/NCDLR       d972ff680515ea4c0fb0ce2f31fddc164d710944
  OVANet   github.com/VisionLearningGroup/OVANet (main, read 2026-11-30)
"""
import time
from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_runtime import DEVICE, vectorized_aug
import kr_modules as KR
import da_common as DC
import etf_da
from etf_da import WEAK_P, STRONG_P, BS, N_LAB_BS, SpecEnc, ETFHead, spec_stats, embed

N_UNKNOWN_SLOTS = 3                     # A2 section 3: three unknown classes are given
CONTRAST_TEMP = 0.1                     # A2 section 4 change 3 (TRAILER official: info_nce_logits temperature 1.0, utils/losses.py)
SK_EPS = 0.05                           # TRAILER train_trailer.py SinkhornKnopp(epsilon_sk=0.05); NCDLR config epsilon_sk 0.05
SK_ITERS = 3                            # TRAILER num_iters_sk=3; NCDLR config num_iters_sk 3

# ---- TRAILER (train_trailer.py, utils/losses.py, utils/sinkhorn_knopp.py, models/resnet_cifar.py)
TRAILER_ALPHA_WARMUP = 5.0              # train_trailer.py: warm-up loss "+ 5 * loss_reg"
TRAILER_ALPHA = 1.0                     # train_trailer.py: training-phase loss "+ loss_reg"
TRAILER_ENTROPY_TEMP = 0.3              # args.entropy_q = 0.3 (CIFAR-10): temperature of softmax(class_logit / entropy_q); q uniform
TRAILER_PU_MIX_WEIGHT = 0.03            # loss_pu = var_loss + 0.03 * reg_mix_log
TRAILER_PU_BETA = 0.3                   # Beta(0.3, 0.3) mixing coefficient
TRAILER_PU_THRESHOLD = 0.5              # target_u_pu / target_pu_max_old > 0.5 -> known, < 0.5 -> novel
TRAILER_PU_HIDDEN = 256                 # A2.1 S6: 64-256-256-2 (official 512-1000-1000-2), input = detached encoder output
TRAILER_PSEUDO_EPOCH = 100              # A2.1 S6: one pseudo-epoch = 100 steps (official: one pass over the unlabelled set)
TRAILER_RHO_START, TRAILER_RHO_END = 0.3, 0.9   # --rho 0.3,0.9; A2: ramp over phase 2 (official: epochs 15 to 30 of 200)
TRAILER_TAUS = DC.TRAILER_TAUS          # selection grid (A2 section 7); official CIFAR-10 value 0.3 first
TRAILER_TAU_DEFAULT = 0.3               # args.temparature = 0.3 (CIFAR-10), used only when no selection file is given (smoke runs)

# ---- NCDLR (train.py, utils/sinkhorn_knopp.py, utils/sk_memory.py, config/cifar50_50.yaml)
NCDLR_OUTER_ITERS = 10                  # num_outer_iters: 10
NCDLR_LR_W = 0.1                        # lr_w: 0.1
NCDLR_MOMENTUM = 0.99                   # Balanced_sinkhorn: SGD(lr=args.lr_w, momentum=0.99)
NCDLR_CLIP = 1.0                        # clip_grad_norm_(self.sk.parameters(), 1)
NCDLR_GAMMA = 500.0                     # gamma: 500
NCDLR_K_INIT = 5.0                      # Imbalanced_SinkhornKnopp.learn_k = ones(1) * 5
NCDLR_BUFFER = 2048                     # SKMemory(K=2048)
NCDLR_ALPHA = 1.0                       # A2: L = L_s + alpha * L_u, alpha = 1

# ---- OVANet (train.py, utils/loss.py, models/basenet.py, eval.py, configs/office-train-config_ODA.yaml)
OVA_TEMP = 0.05                         # ResClassifier_MME(temp=0.05)
OVA_MULTI = 0.1                         # args.multi = 0.1: weight of open_entropy on the target
OVA_THRESHOLD = 0.5                     # eval.py: ind_unk = where(pred_unk > 0.5)
OVA_KMEANS_K = 3                        # A2 section 5.2
OVA_LOG_EPS = 1e-8                      # ova_loss: log(p + 1e-8)
OVA_ENT_EPS = 1e-8                      # open_entropy: log(p + 1e-8)


# ----------------------------------------------------------------------------- config
@dataclass
class BaseConfig:
    method: str
    steps: int = 1500
    warmup: int = 300                   # phase 1 length (TRAILER, NCDLR); OVANet has no phases
    epoch_len: int = TRAILER_PSEUDO_EPOCH
    tau: float = TRAILER_TAU_DEFAULT    # TRAILER classification temperature
    lr: float = 1e-3
    wd: float = 1e-4
    d: int = 128

    @staticmethod
    def smoke(method, n, **kw):
        n = int(n)
        return BaseConfig(method=method, steps=n, warmup=0 if method == 'ovanet' else max(2, n // 4),
                          epoch_len=max(1, n // 10), **kw)


def _finite(x, what):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError(f'non-finite {what}')


# ----------------------------------------------------------------------------- shared loss pieces
def info_nce(feat, temp=CONTRAST_TEMP):
    """InfoNCE of two views stacked as [view1 (B rows); view2 (B rows)]. Same construction as info_nce_logits in the official
    TRAILER utils/losses.py (positive first, 2B-2 negatives, cross-entropy with label 0), temperature from the argument."""
    f = F.normalize(feat, dim=1)
    n = f.shape[0]
    B = n // 2
    sim = f @ f.T
    idx = torch.arange(B, device=f.device)
    pos = torch.cat([sim[idx, idx + B], sim[idx + B, idx]])
    neg_mask = ~torch.eye(n, dtype=torch.bool, device=f.device)
    neg_mask[idx, idx + B] = False
    neg_mask[idx + B, idx] = False
    neg = sim[neg_mask].view(n, n - 2)
    logits = torch.cat([pos[:, None], neg], 1) / temp
    return F.cross_entropy(logits, torch.zeros(n, dtype=torch.long, device=f.device))


def sinkhorn_trailer(logits, eps=SK_EPS, iters=SK_ITERS, return_plan=False):
    """TRAILER utils/sinkhorn_knopp.py with imb_factor = 1 (uniform class marginal r, uniform sample marginal c).
    logits (B, K) cosines. Returns (B, K) soft assignments with rows summing to 1 (columns of the plan normalised, as in the official
    code: (Q / Q.sum(0)).t()). With return_plan=True also the plan after the last iteration (its sample marginal is exactly 1/B)."""
    with torch.no_grad():
        q = logits.double() / eps
        q = q - q.max()
        Q = torch.exp(q).t()                                   # (K, B)
        K, B = Q.shape
        Q = Q / Q.sum()
        r = torch.full((K,), 1.0 / K, dtype=Q.dtype, device=Q.device)
        c = torch.full((B,), 1.0 / B, dtype=Q.dtype, device=Q.device)
        for _ in range(iters):
            Q = Q * (r / Q.sum(1)).unsqueeze(1)
            Q = Q * (c / Q.sum(0)).unsqueeze(0)
        out = (Q / Q.sum(0, keepdim=True)).t().float()
        _finite(out, 'sinkhorn output')
    return (out, Q) if return_plan else out


def vpu_loss(logp_u, logp_l):
    """Variational PU loss (TRAILER train_trailer.py var_loss): logsumexp(log p_u) - log n_u - mean(log p_l); p = probability of the
    positive (known) class."""
    return torch.logsumexp(logp_u, 0) - float(np.log(len(logp_u))) - logp_l.mean()


def vpu_mix_reg(logp_mix, target_log_in):
    """mean((log target - log p_mix)^2) of the vPU mixup regulariser (target_log_in = log of the mixed target)."""
    return ((target_log_in - logp_mix) ** 2).mean()


def entropy_kl_uniform(logits_w, temp=TRAILER_ENTROPY_TEMP):
    """TRAILER entropy regulariser: KL(mean_batch softmax(logits / 0.3) || uniform over the K slots)."""
    p = F.softmax(logits_w / temp, dim=1).mean(0).clamp_min(1e-8)
    q = torch.full_like(p, 1.0 / p.numel())
    return (p * torch.log(p / q)).sum()


def trailer_schedule(step, steps, warmup, epoch_len=TRAILER_PSEUDO_EPOCH):
    """Per-step schedule table of TRAILER. Phase 1 = steps [0, warmup): alpha 5, no label refinery, no pseudo-label losses.
    Phase 2 = [warmup, steps): alpha 1, PU refinery on, lambda goes linearly 1 -> 0 over the phase (L_cls = lam * L_proto + (1 - lam) * L_etf)."""
    p2 = step >= warmup
    prog = float(np.clip((step - warmup) / max(1, steps - warmup - 1), 0.0, 1.0)) if p2 else 0.0
    lam = 1.0 - prog if p2 else 1.0
    return dict(step=int(step), phase=2 if p2 else 1, alpha=TRAILER_ALPHA if p2 else TRAILER_ALPHA_WARMUP, lam=lam,
                w=(1.0 - lam) if p2 else 0.0, pu_refine=bool(p2))


def trailer_rho(step_done, steps, warmup, epoch_len=TRAILER_PSEUDO_EPOCH):
    """Class-wise selection ratio R used for the epoch that follows the selection made at the end of step `step_done`.
    0.3 until phase 2 starts, then a linear ramp that reaches 0.9 at the last selection that is ever used (step steps - epoch_len)."""
    prog = float(np.clip((step_done - warmup) / max(1, steps - warmup - epoch_len), 0.0, 1.0))
    return TRAILER_RHO_START + (TRAILER_RHO_END - TRAILER_RHO_START) * prog


# ----------------------------------------------------------------------------- NCDLR relaxed optimal transport
class RelaxedOT(nn.Module):
    """Imbalanced Sinkhorn-Knopp with a learnable cluster-size prior and a feature buffer (NCDLR utils/sinkhorn_knopp.py:
    Imbalanced_SinkhornKnopp / Balanced_sinkhorn, utils/sk_memory.py: SKMemory).

    w = softmax(i / (K-1) * log sigmoid(k)), k = learn_k initialised at 5; w0 = softmax(-i/(K-1) * log(e^-5 + 1)) is w at k = 5.
    The buffer holds the J most recent weak-view cosine rows; rows of the plan are re-ordered by the mean buffer mass of each prototype
    (descending) before w is applied. Regulariser (official): nn.KLDivLoss('batchmean')(log w, w0) on (K,1) tensors
    = KL(w0 || w) / K, weighted by gamma."""

    def __init__(self, K, J=NCDLR_BUFFER, eps=SK_EPS, iters=SK_ITERS, outer=NCDLR_OUTER_ITERS, lr_w=NCDLR_LR_W,
                 momentum=NCDLR_MOMENTUM, clip=NCDLR_CLIP, gamma=NCDLR_GAMMA, k_init=NCDLR_K_INIT):
        super().__init__()
        self.K, self.J, self.eps, self.iters, self.outer, self.clip, self.gamma = K, J, eps, iters, outer, clip, gamma
        self.learn_k = nn.Parameter(torch.ones(1) * k_init)
        self.register_buffer('pos', torch.arange(K, dtype=torch.float32) / (K - 1))
        self.register_buffer('memory', torch.zeros(J, K))
        self.index = 0
        self.filled = False
        self.opt = torch.optim.SGD([self.learn_k], lr=lr_w, momentum=momentum)

    def w(self):
        return torch.softmax(self.pos * torch.log(torch.sigmoid(self.learn_k)), dim=0)

    def log_w(self):
        return torch.log_softmax(self.pos * torch.log(torch.sigmoid(self.learn_k)), dim=0)

    def w0(self):
        return torch.softmax(-self.pos * float(np.log(np.exp(-5.0) + 1.0)), dim=0)

    def reg(self):
        """Official regulariser KLDivLoss(reduction='batchmean')(log w, w0) on K x 1 tensors."""
        w0 = self.w0()
        return (w0 * (torch.log(w0) - self.log_w())).sum() / self.K

    def plan(self, memory=None):
        """Differentiable (w.r.t. learn_k) transport plan for the buffer; (J, K) rows sum to 1. Order step as in the official code."""
        mem = self.memory if memory is None else memory
        q = (mem - mem.max()) / self.eps
        Q = torch.exp(q).t()                                    # (K, J)
        J = Q.shape[1]
        order = torch.argsort(Q.sum(1), descending=True)
        Q = Q[order]
        Q = Q / Q.sum()
        w = self.w()
        for _ in range(self.iters):
            Q = Q / Q.sum(1, keepdim=True)
            Q = Q * w.unsqueeze(1)
            Q = torch.clamp(Q, min=1e-16)
            Q = Q / Q.sum(0, keepdim=True)
            Q = Q / J
        Q = Q * J
        Q = Q[torch.argsort(order)]
        return Q.t()

    @torch.no_grad()
    def update_buffer(self, logits):
        """Ring-buffer update (SKMemory.update_memory). The first call fills the buffer with repeats of the batch (SKMemory.initial).
        Returns the buffer rows written by this call."""
        b = logits.shape[0]
        if not self.filled:
            reps = -(-self.J // b)
            self.memory.copy_(logits.repeat(reps, 1)[:self.J])
            self.filled = True
        ids = (torch.arange(b, device=logits.device) + self.index) % self.J
        self.memory.index_copy_(0, ids, logits)
        self.index = (self.index + b) % self.J
        return ids

    def forward(self, logits):
        """One call of Balanced_sinkhorn: update the buffer with `logits` (weak-view cosines of the new unlabelled windows, detached), then
        `outer` times: plan -> loss = -mean_i <Q_i, buffer_i> + gamma * reg -> SGD step on learn_k (grad clip). Returns the detached
        assignments (len(logits), K) of the new windows from the last plan (rows sum to 1)."""
        ids = self.update_buffer(logits.detach())
        for _ in range(self.outer):
            Q = self.plan()
            loss = -torch.mean(torch.sum(Q * self.memory, dim=1)) + self.gamma * self.reg()
            _finite(loss, 'NCDLR transport loss')
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.learn_k], self.clip)
            self.opt.step()
        out = Q.detach()[ids]
        _finite(out, 'NCDLR assignment')
        return out


def ncdlr_loss(cos, targets):
    """NCDLR train.py mse(): mean over samples of -sum_k targets_k * cos_k (named mse in the official code)."""
    return torch.mean(-torch.sum(targets * cos, dim=-1), dim=-1)


# ----------------------------------------------------------------------------- OVANet
class CosineClassifier(nn.Module):
    """ResClassifier_MME (models/basenet.py): normalised input, bias-free linear layer, divided by the temperature. weight_norm()
    re-normalises every weight row (the official train.py calls C2.weight_norm() before every step)."""

    def __init__(self, in_dim, n_out, temp=OVA_TEMP):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_out, bias=False)
        self.fc.weight.data.normal_(0.0, 0.1)                   # ResClassifier_MME.weights_init
        self.tmp = temp

    def forward(self, x):
        return self.fc(F.normalize(x)) / self.tmp

    @torch.no_grad()
    def weight_norm(self):
        w = self.fc.weight.data
        self.fc.weight.data = w.div(w.norm(p=2, dim=1, keepdim=True))


def ova_loss(out_open, label):
    """utils/loss.py ova_loss. out_open (B, 2, K) logits of the one-vs-all heads (index 1 = 'is this class', index 0 = 'is not'),
    label (B,). Returns (positive loss, hardest-negative loss)."""
    assert out_open.dim() == 3 and out_open.size(1) == 2
    p = F.softmax(out_open, 1)
    label_p = torch.zeros(p.size(0), p.size(2), device=p.device).long()
    label_p[torch.arange(p.size(0), device=p.device), label] = 1
    label_n = 1 - label_p
    pos = torch.mean(torch.sum(-torch.log(p[:, 1, :] + OVA_LOG_EPS) * label_p, 1))
    neg = torch.mean(torch.max(-torch.log(p[:, 0, :] + OVA_LOG_EPS) * label_n, 1)[0])
    return pos, neg


def open_entropy(out_open):
    """utils/loss.py open_entropy: mean over windows and classes of the entropy of the (is / is not) pair."""
    assert out_open.dim() == 3 and out_open.size(1) == 2
    p = F.softmax(out_open, 1)
    return torch.mean(torch.mean(torch.sum(-p * torch.log(p + OVA_ENT_EPS), 1), 1))


def ova_decide(C1, C2, feat, thr=OVA_THRESHOLD):
    """eval.py: pred = arg-max of C1; pred_unk = softmax(C2(feat).view(B,2,-1), 1)[b, 0, pred]; unknown if pred_unk > thr."""
    out1 = F.softmax(C1(feat), 1)
    pred = out1.argmax(1)
    o = F.softmax(C2(feat).view(feat.shape[0], 2, -1), 1)
    unk = o[torch.arange(feat.shape[0], device=feat.device), 0, pred]
    return pred, unk, unk > thr


# ----------------------------------------------------------------------------- shared run scaffolding
def _prepare(bundle, seed):
    """Labelled sample, pool order [labelled, unlabelled], seeds: exactly the order of etf_da.run_etf."""
    known = list(bundle.known)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X_all, y_all = bundle.X_all, bundle.y_all
    lab = DC.balanced_labels(rng, known, bundle.meta['train_installation'], bundle.meta['train_measurement'], bundle.y_src)
    unl = np.setdiff1d(np.arange(len(X_all)), lab)
    gi = np.concatenate([lab, unl])
    yl_idx = np.array([known.index(c) for c in y_all[lab]])
    P = SimpleNamespace(known=known, n_known=len(known), X_all=X_all, lab=lab, unl=unl, n_lab=len(lab), N=len(gi), yl_idx=yl_idx,
                        ylt=torch.tensor(yl_idx, dtype=torch.long, device=DEVICE), yu_EVAL_ONLY=y_all[unl],
                        XA=torch.tensor(X_all[gi], device=DEVICE),
                        batch_rng=torch.Generator(device=DEVICE).manual_seed(seed + 10000))
    return P


def _batch(P):
    bl = torch.randint(0, P.n_lab, (N_LAB_BS,), device=DEVICE, generator=P.batch_rng)
    bu = torch.randint(P.n_lab, P.N, (BS - N_LAB_BS,), device=DEVICE, generator=P.batch_rng)
    return bl, bu


def _last_occurrence(idx):
    """Batch positions of the last occurrence of every distinct pool index (the batch is drawn with replacement; scattering duplicate
    indices into a state table would be order-dependent, this makes it deterministic)."""
    uniq, inv = torch.unique(idx, return_inverse=True)
    return torch.zeros(len(uniq), dtype=torch.long, device=idx.device).scatter_reduce(
        0, inv, torch.arange(len(idx), device=idx.device), 'amax', include_self=False)


def _make_encoder(P):
    mu_s, sd_s = spec_stats(P.X_all)
    return SpecEnc(P.X_all.shape[1], mu_s, sd_s).to(DEVICE)


def _con_head(d):
    return nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))


def _assemble(bundle, cfg, hp, seed, P, rules, main_rule, secondary_rule, y_ev, extra, art, t0, log, method):
    """Evaluate the named rules on T_eval and build the results_exp2.json entry (layout of etf_da.run_etf)."""
    known = P.known
    out = {}
    for name in [main_rule] + ([secondary_rule] if secondary_rule else []):
        raw, info = rules[name]()
        op, m2 = DC.evaluate_clusters(KR, y_ev, raw, known)
        if info['status'] != 'ok':
            m2.update(all=float('nan'), new=float('nan'), nmi=float('nan'))
        info = {k: v for k, v in info.items() if k != 'centers'} | ({'centers': info['centers']} if info.get('centers') is not None else {})
        out[name] = dict(openset=op, M2=m2, info=info, raw=raw)
    op_main, m2_main = out[main_rule]['openset'], out[main_rule]['M2']
    res = dict(n_labeled=int(P.n_lab), n_unlabeled=int(len(P.unl)), n_val=int(len(y_ev)), labeled_idx=P.lab.tolist(),
               args=dict(asdict(cfg), seed=seed),
               da_v1=dict(eval_part=bundle.eval_part, use_adapt=True, n_source=int(bundle.n_src), n_adapt_appended=int(bundle.n_adapt),
                          n_eval=int(len(y_ev))))
    res['M2_GCD+半监督KMeans'] = dict(V=m2_main)
    res['openset'] = dict(V=op_main)
    res['da_v2'] = dict(method=method, main_rule=main_rule, secondary_rule=secondary_rule, hparams=hp,
                        wall_seconds=float(time.time() - t0), vmd_bank_sha256=None, **extra)
    for name in out:
        res['da_v2'][name] = dict(openset=out[name]['openset'], M2=out[name]['M2'], info=out[name]['info'])
    art = dict(art, raw_eval={k: v['raw'] for k, v in out.items()}, y_eval=y_ev,
               kmeans_centers=out.get('rule_kmeans', {}).get('info', {}).get('centers'))
    log(f'[RESULT] {method} H={op_main["H"]:.4f} known_acc={op_main["known_acc"]:.4f} unk_recall={op_main["unk_recall"]:.4f} '
        f'({time.time() - t0:.0f}s)')
    return res, art


def _etf5_rules(P, K, enc, head, bundle, seed, etf_np):
    """Inference of TRAILER and NCDLR: nearest of the K = 5 ETF vectors (0, 1 known; 2 to 4 unknown slots). Secondary rule:
    windows that land in an unknown slot are re-clustered by k-means (k = 3, fitted on the T_adapt windows that land in an unknown slot).
    T_eval is read here, once. Returns (rules, y_ev, art_part)."""
    n_known = P.n_known
    z_lab = embed(enc, head, P.X_all[P.lab])
    z_ad = embed(enc, head, bundle.X_adapt) if bundle.n_adapt else np.zeros((0, etf_np.shape[1]))
    raw_ad = (z_ad @ etf_np.T).argmax(1) if len(z_ad) else np.zeros(0, int)
    X_ev, y_ev = bundle.load_eval()
    z_ev = embed(enc, head, X_ev)
    raw5 = (z_ev @ etf_np.T).argmax(1)
    rej_ad, rej_ev = raw_ad >= n_known, raw5 >= n_known

    def rule_nearest():
        return raw5.copy(), dict(status='ok')

    def rule_kmeans():
        raw = raw5.copy()
        lab_k, info = DC.kmeans_unknown(z_ad[rej_ad], z_ev[rej_ev], k=N_UNKNOWN_SLOTS, seed=seed)
        raw[rej_ev] = n_known + lab_k
        return raw, info

    art = dict(z_adapt=z_ad, z_lab=z_lab, z_eval=z_ev)
    return {'rule_nearest_slot': rule_nearest, 'rule_kmeans': rule_kmeans}, y_ev, art, dict(n_adapt_rejected=int(rej_ad.sum()),
                                                                                             n_eval_rejected=int(rej_ev.sum()))


# ----------------------------------------------------------------------------- TRAILER
def run_trailer(bundle, cfg, seed, log=print):
    t0 = time.time()
    P = _prepare(bundle, seed)
    n_known, K, N, n_lab = P.n_known, P.n_known + N_UNKNOWN_SLOTS, P.N, P.n_lab
    nb_u = BS - N_LAB_BS
    enc = _make_encoder(P)
    head = ETFHead(K, cfg.d, 0).to(DEVICE)
    con = _con_head(cfg.d).to(DEVICE)
    aux = nn.Sequential(nn.Linear(64, TRAILER_PU_HIDDEN), nn.ReLU(), nn.Linear(TRAILER_PU_HIDDEN, TRAILER_PU_HIDDEN), nn.ReLU(),
                        nn.Linear(TRAILER_PU_HIDDEN, 2), nn.LogSoftmax(dim=1)).to(DEVICE)
    params = list(enc.parameters()) + list(head.parameters()) + list(con.parameters()) + list(aux.parameters())
    opt = torch.optim.Adam(params, cfg.lr, weight_decay=cfg.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    etf = head.etf
    etf_np = DC.make_etf(K, cfg.d, 0).astype(np.float64)
    beta = torch.distributions.beta.Beta(TRAILER_PU_BETA, TRAILER_PU_BETA)
    mask_known = torch.zeros(K, device=DEVICE); mask_known[:n_known] = 1.0
    mask_novel = 1.0 - mask_known

    # state written by the pseudo-epochs (official train_stat)
    PCLS = torch.zeros(N, dtype=torch.long, device=DEVICE)       # last pseudo class (after refinery) of every pool window
    PSCORE = torch.zeros(N, device=DEVICE)
    VISIT = torch.zeros(N, dtype=torch.bool, device=DEVICE)
    PROB = torch.zeros(N, dtype=torch.bool, device=DEVICE)       # selected (class-wise top rho) at the end of the previous pseudo-epoch
    FEAT = torch.zeros(N, cfg.d, device=DEVICE)                  # last weak-view z of every pool window
    PROTO = torch.zeros(K, cfg.d, device=DEVICE); PROTO[:n_known] = etf[:n_known]
    pu_max_old, pu_max = -float('inf'), -float('inf')
    epoch_log, loss_trace = [], []
    log(f'[trailer] {bundle.name} seed={seed} K={K} n_lab={n_lab} n_unl={len(P.unl)} (adapt {bundle.n_adapt}) steps={cfg.steps} tau={cfg.tau}')

    def epoch_end(step_done):
        nonlocal PROTO, pu_max_old, pu_max
        rho = trailer_rho(step_done, cfg.steps, cfg.warmup, cfg.epoch_len)
        prob = torch.zeros(N, dtype=torch.bool, device=DEVICE)
        cls_np, score_np, vis = PCLS.cpu().numpy(), PSCORE.cpu().numpy(), VISIT.cpu().numpy()
        chosen = np.zeros(N, bool)
        proto = PROTO.clone()
        n_per = []
        for j in range(K):
            idx = np.where((cls_np == j) & vis)[0]
            n_per.append(int(len(idx)))
            if len(idx) == 0:
                continue
            if j >= n_known:
                proto[j] = FEAT[torch.as_tensor(idx, device=DEVICE)].mean(0)
            order = idx[np.argsort(-score_np[idx], kind='stable')]
            chosen[order[:int(len(idx) * rho)]] = True
        PROTO = F.normalize(proto, dim=1)
        prob[torch.as_tensor(np.where(chosen)[0], device=DEVICE)] = True
        PROB.copy_(prob)
        pu_max_old, pu_max = pu_max, -float('inf')
        yu = P.yu_EVAL_ONLY
        v_u = vis[n_lab:]
        rec = dict(step=int(step_done), rho=float(rho), n_visited=int(vis.sum()), n_pseudo_per_slot=n_per, n_selected=int(chosen.sum()),
                   n_selected_known=int(chosen[cls_np < n_known].sum()), n_selected_novel=int(chosen[cls_np >= n_known].sum()),
                   pu_max_old=float(pu_max_old))
        if v_u.any():     # diagnostic with true labels, EVALUATION ONLY, never fed back
            rec['pseudo_known_vs_novel_acc_EVAL_ONLY'] = float(((cls_np[n_lab:][v_u] < n_known) == np.isin(yu[v_u], P.known)).mean())
        epoch_log.append(rec)
        log('[EPOCH] ' + ' '.join(f'{a}={b:.3f}' if isinstance(b, float) else f'{a}={b}' for a, b in rec.items() if not a.endswith('_EVAL_ONLY')))

    for step in range(cfg.steps):
        enc.train(); head.train(); con.train(); aux.train()
        sc = trailer_schedule(step, cfg.steps, cfg.warmup, cfg.epoch_len)
        bl, bu = _batch(P)
        bpos = torch.cat([bl, bu])
        x = P.XA[bpos]
        xw, xs = vectorized_aug(x, WEAK_P), vectorized_aug(x, STRONG_P)
        f = enc(torch.cat([xw, xs]))                                  # (256, 64)
        z = head(f)
        zw, zs = z[:BS], z[BS:]
        lw, ls = zw @ etf.T, zs @ etf.T                               # cosines (the official logits carry no temperature)
        # rough assignment on the weak view of [labelled; unlabelled] (official), unlabelled part
        pseudo = sinkhorn_trailer(lw.detach())[N_LAB_BS:].clone()
        # PU head on the detached encoder output
        logp = aux(f.detach())                                        # (256, 2); column 1 = log p(known)
        pu_max = max(pu_max, float(logp[:, 1].detach().max().exp()))
        logp_l, logp_u = logp[:N_LAB_BS, 1], logp[N_LAB_BS:BS, 1]
        var_loss = vpu_loss(logp_u, logp_l)
        lam_mix = beta.sample().to(DEVICE)
        xl_perm = xw[:N_LAB_BS][torch.randint(0, N_LAB_BS, (nb_u,), device=DEVICE)]   # 32 labelled vs 96 unlabelled: sampled with replacement
        x_mix = lam_mix * xw[N_LAB_BS:] + (1 - lam_mix) * xl_perm
        logp_mix = aux(enc(x_mix).detach())[:, 1]
        target = (lam_mix * logp_u.exp() + (1 - lam_mix) * 1.0).clamp_min(1e-8)
        loss_pu = var_loss + TRAILER_PU_MIX_WEIGHT * vpu_mix_reg(logp_mix, torch.log(target))
        # label refinery from the PU head (phase 2 only)
        if sc['pu_refine'] and np.isfinite(pu_max_old):
            with torch.no_grad():
                t_pu = logp_u.exp() / pu_max_old
                pos, neg = t_pu > TRAILER_PU_THRESHOLD, t_pu < TRAILER_PU_THRESHOLD
                pseudo[pos] = pseudo[pos] * mask_known
                pseudo[neg] = pseudo[neg] * mask_novel
        score, pl = pseudo.max(1)
        with torch.no_grad():
            last = _last_occurrence(bu)
            u = bu[last]
            PCLS[u], PSCORE[u], VISIT[u], FEAT[u] = pl[last], score[last], True, zw[N_LAB_BS:].detach()[last]
        loss_reg = entropy_kl_uniform(lw)
        loss_con = info_nce(con(z))
        loss_sup = F.cross_entropy(lw[:N_LAB_BS] / cfg.tau, P.ylt[bl])
        parts = dict(sup=loss_sup, con=loss_con, pu=loss_pu, reg=loss_reg)
        loss = loss_sup + loss_con + loss_pu + sc['alpha'] * loss_reg
        if sc['phase'] == 2:
            sel = PROB[bu]
            ch_novel, ch_known = sel & (pl >= n_known), sel & (pl < n_known)
            ce_u = F.cross_entropy(ls[N_LAB_BS:] / cfg.tau, pl, reduction='none')
            zero = torch.zeros((), device=DEVICE)
            l_ce_unsup = (ce_u[ch_novel].mean() if ch_novel.any() else zero) + (ce_u[ch_known].mean() if ch_known.any() else zero)
            l_proto = (F.cross_entropy(zw[N_LAB_BS:] @ PROTO.T / cfg.tau, pl, reduction='none')[ch_novel].mean() if ch_novel.any() else zero)
            loss = loss + sc['lam'] * l_proto + sc['w'] * l_ce_unsup
            parts.update(proto=l_proto, ce_unsup=l_ce_unsup)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}: ' + ', '.join(f'{k}={float(v.detach()):.4g}' for k, v in parts.items()))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        loss_trace.append(float(loss.detach()))
        if (step + 1) % cfg.epoch_len == 0 and step + 1 < cfg.steps:
            epoch_end(step + 1)
        if (step + 1) % 300 == 0 or step + 1 == cfg.steps:
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss.detach()):.3f} ' + ' '.join(f'{k}={float(v.detach()):.3f}' for k, v in parts.items()))

    rules, y_ev, art, rej = _etf5_rules(P, K, enc, head, bundle, seed, etf_np)
    extra = dict(schedule=dict(steps=cfg.steps, warmup=cfg.warmup, epoch_len=cfg.epoch_len, alpha_warmup=TRAILER_ALPHA_WARMUP,
                               alpha=TRAILER_ALPHA, rho=[TRAILER_RHO_START, TRAILER_RHO_END]),
                 epoch_log=epoch_log, **rej)
    art.update(loss_trace=loss_trace, epoch_log=epoch_log, labeled_idx=P.lab)
    return _assemble(bundle, cfg, dict(tau=cfg.tau), seed, P, rules, 'rule_nearest_slot', 'rule_kmeans', y_ev, extra, art, t0, log, 'trailer')


# ----------------------------------------------------------------------------- NCDLR
def run_ncdlr(bundle, cfg, seed, log=print):
    t0 = time.time()
    P = _prepare(bundle, seed)
    n_known, K, n_lab = P.n_known, P.n_known + N_UNKNOWN_SLOTS, P.n_lab
    enc = _make_encoder(P)
    head = ETFHead(K, cfg.d, 0).to(DEVICE)
    con = _con_head(cfg.d).to(DEVICE)
    ot = RelaxedOT(K).to(DEVICE)
    params = list(enc.parameters()) + list(head.parameters()) + list(con.parameters())
    opt = torch.optim.Adam(params, cfg.lr, weight_decay=cfg.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    etf = head.etf
    etf_np = DC.make_etf(K, cfg.d, 0).astype(np.float64)
    loss_trace, ot_log = [], []
    log(f'[ncdlr] {bundle.name} seed={seed} K={K} n_lab={n_lab} n_unl={len(P.unl)} (adapt {bundle.n_adapt}) steps={cfg.steps}')
    for step in range(cfg.steps):
        enc.train(); head.train(); con.train()
        bl, bu = _batch(P)
        x = P.XA[torch.cat([bl, bu])]
        xw, xs = vectorized_aug(x, WEAK_P), vectorized_aug(x, STRONG_P)
        z = head(enc(torch.cat([xw, xs])))
        zw, zs = z[:BS], z[BS:]
        cos_s = zs @ etf.T
        l_s = ncdlr_loss(cos_s[:N_LAB_BS], F.one_hot(P.ylt[bl], K).float())
        parts = dict(s=l_s)
        if step < cfg.warmup:                                           # phase 1: L_s + two-view InfoNCE (A2 5.1 change 1)
            l_con = info_nce(con(z))
            loss = l_s + l_con
            parts['con'] = l_con
        else:                                                           # phase 2: L_s + alpha * L_u, no contrastive term
            Q = ot((zw[N_LAB_BS:] @ etf.T).detach())                    # weak view -> buffer -> Q over all K slots
            l_u = ncdlr_loss(cos_s[N_LAB_BS:], Q)                       # strong view supervised by the weak-view Q
            loss = l_s + NCDLR_ALPHA * l_u
            parts['u'] = l_u
            if (step + 1) % 100 == 0 or step + 1 == cfg.steps:
                ot_log.append(dict(step=step + 1, learn_k=float(ot.learn_k.detach()), w=ot.w().detach().tolist(),
                                   hard_counts=np.bincount(Q.argmax(1).cpu().numpy(), minlength=K).tolist()))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}: ' + ', '.join(f'{k}={float(v.detach()):.4g}' for k, v in parts.items()))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        loss_trace.append(float(loss.detach()))
        if (step + 1) % 300 == 0 or step + 1 == cfg.steps:
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss.detach()):.3f} ' + ' '.join(f'{k}={float(v.detach()):.3f}' for k, v in parts.items()))
    rules, y_ev, art, rej = _etf5_rules(P, K, enc, head, bundle, seed, etf_np)
    extra = dict(schedule=dict(steps=cfg.steps, warmup=cfg.warmup, buffer=NCDLR_BUFFER, outer_iters=NCDLR_OUTER_ITERS, gamma=NCDLR_GAMMA,
                               lr_w=NCDLR_LR_W, eps=SK_EPS, sk_iters=SK_ITERS), ot_log=ot_log, **rej)
    art.update(loss_trace=loss_trace, ot_log=ot_log, labeled_idx=P.lab)
    return _assemble(bundle, cfg, {}, seed, P, rules, 'rule_nearest_slot', 'rule_kmeans', y_ev, extra, art, t0, log, 'ncdlr')


# ----------------------------------------------------------------------------- OVANet
def run_ovanet(bundle, cfg, seed, log=print):
    t0 = time.time()
    P = _prepare(bundle, seed)
    n_known, n_lab = P.n_known, P.n_lab
    nb_u = BS - N_LAB_BS
    G = _make_encoder(P)
    C1 = CosineClassifier(64, n_known).to(DEVICE)
    C2 = CosineClassifier(64, 2 * n_known).to(DEVICE)
    params = list(G.parameters()) + list(C1.parameters()) + list(C2.parameters())
    opt = torch.optim.Adam(params, cfg.lr, weight_decay=cfg.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    loss_trace = []
    log(f'[ovanet] {bundle.name} seed={seed} n_lab={n_lab} n_unl={len(P.unl)} (adapt {bundle.n_adapt}) steps={cfg.steps}')
    for step in range(cfg.steps):
        G.train(); C1.train(); C2.train()
        bl, bu = _batch(P)
        C2.weight_norm()
        xs_ = vectorized_aug(P.XA[bl], STRONG_P)                        # source: the 32 labelled windows
        xt_ = vectorized_aug(P.XA[bu], STRONG_P)                        # target: the 96 unlabelled windows (source rest + T_adapt)
        feat_s = G(xs_)
        out_s = C1(feat_s)
        out_open = C2(feat_s).view(N_LAB_BS, 2, -1)
        loss_s = F.cross_entropy(out_s, P.ylt[bl])
        pos, neg = ova_loss(out_open, P.ylt[bl])
        loss_open = 0.5 * (pos + neg)
        feat_t = G(xt_)
        ent = open_entropy(C2(feat_t).view(nb_u, 2, -1))
        loss = loss_s + loss_open + OVA_MULTI * ent
        parts = dict(s=loss_s, pos=pos, neg=neg, ent=ent)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite loss at step {step}: ' + ', '.join(f'{k}={float(v.detach()):.4g}' for k, v in parts.items()))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        loss_trace.append(float(loss.detach()))
        if (step + 1) % 300 == 0 or step + 1 == cfg.steps:
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss.detach()):.3f} ' + ' '.join(f'{k}={float(v.detach()):.3f}' for k, v in parts.items()))

    @torch.no_grad()
    def decide(X):
        G.eval(); C1.eval(); C2.eval()
        preds, rej, feats = [], [], []
        for i in range(0, len(X), 256):
            f = G(torch.as_tensor(X[i:i + 256], dtype=torch.float32, device=DEVICE))
            p, _, r = ova_decide(C1, C2, f)
            preds.append(p.cpu()); rej.append(r.cpu()); feats.append(f.double().cpu())
        out = (torch.cat(preds).numpy(), torch.cat(rej).numpy(), torch.cat(feats).numpy()) if len(X) else \
            (np.zeros(0, int), np.zeros(0, bool), np.zeros((0, 64)))
        if not np.isfinite(out[2]).all():
            raise FloatingPointError('non-finite OVANet feature')
        return out

    pred_lab, _, f_lab = decide(P.X_all[P.lab])
    pred_ad, rej_ad, f_ad = decide(bundle.X_adapt)
    X_ev, y_ev = bundle.load_eval()                                      # T_eval is read here, once
    pred_ev, rej_ev, f_ev = decide(X_ev)

    def rule_ova():
        raw = pred_ev.copy()
        lab_k, info = DC.kmeans_unknown(f_ad[rej_ad], f_ev[rej_ev], k=OVA_KMEANS_K, seed=seed)     # 64-d, L2-normalised inside
        raw[rej_ev] = n_known + lab_k
        return raw, info

    art = dict(z_adapt=f_ad, z_lab=f_lab, z_eval=f_ev, loss_trace=loss_trace, labeled_idx=P.lab)
    extra = dict(schedule=dict(steps=cfg.steps, temp=OVA_TEMP, multi=OVA_MULTI, threshold=OVA_THRESHOLD),
                 n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()))
    return _assemble(bundle, cfg, {}, seed, P, {'rule_kmeans': rule_ova}, 'rule_kmeans', None, y_ev, extra, art, t0, log, 'ovanet')


# ----------------------------------------------------------------------------- entry point used by m2_da_v2.py and select_hparams_etf.py
_RUNNERS = {'trailer': run_trailer, 'ncdlr': run_ncdlr, 'ovanet': run_ovanet}


def run_baseline(method, bundle, args, hp, seed, vmd=None, log=print):
    """args needs .steps and .smoke_steps; hp is {'tau': ...} for TRAILER and ignored for NCDLR and OVANet; vmd must be None
    (the baselines do not use the Chapter 3 module). Returns (res, artefacts)."""
    if method not in _RUNNERS:
        raise ValueError(f'unknown baseline {method}')
    if vmd is not None:
        raise ValueError('baselines do not use the VMD bank')
    kw = {'tau': float(hp['tau'])} if (method == 'trailer' and hp and 'tau' in hp) else {}
    if int(args.smoke_steps) > 0:
        cfg = BaseConfig.smoke(method, args.smoke_steps, **kw)
    else:
        cfg = BaseConfig(method=method, steps=int(args.steps), warmup=0 if method == 'ovanet' else 300, **kw)
    return _RUNNERS[method](bundle, cfg, seed, log)
