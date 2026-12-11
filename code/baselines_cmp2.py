"""cmp-cs-v2 baselines on the E0 spectrum encoder: OSBP, DANN + entropy threshold, DCC (register_cmp_v2.md section 3).

Common (register 3.0): encoder SpecEnc (etf_da.py, unchanged; log spectrum + 1-D CNN, 64-d; spectrum statistics from the
labelled source windows + T_adapt), input = per-window z-score (da_common.window_norm), training augmentation WEAK_P
(gpu_runtime.vectorized_aug), Adam 1e-3 / wd 1e-4 / cosine annealing over the run, last model (no target-label model
selection). Training data = labelled source windows (lab_src) + T_adapt windows. Unlabelled source windows are not used.
T_eval is read once, at inference.

Official code read (every constant below names its source; full spec: cmp2-work/spec_dcc_osbp_dann.md):
  OSBP  github.com/ksaito-ut/OPDA_BP                 fae43145adf22588f825db68f0b6255534690853
  DANCE github.com/VisionLearningGroup/DANCE         6d84da24961aca75b011ed5fe185f36c4a3c1b88 (entropy threshold)
  DCC   github.com/Solacex/Domain-Consensus-Clustering 7e9712cca81856bd4767dd3b0c63662f6845c383
  DANN  Ganin & Lempitsky 2015 (arXiv 1409.7495) schedule; thuml/CDAN network.py calc_coeff c904cd3f
Every function returns (final, n_unknown_cat, clu_status, extra, secondary) in the cs_adapter.write_pred convention.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from gpu_runtime import DEVICE, vectorized_aug
import da_common as DC
from etf_da import WEAK_P, SpecEnc, spec_stats

UNKNOWN_BASE = 100
K_UNK = 3                       # pu-v1: set to the true number of unknown classes (2) by the runner


# ----------------------------------------------------------------------------- shared pieces
class GradReverse(torch.autograd.Function):
    """OSBP models/basenet.py lines 7-18: forward identity, backward grad * -lambd."""
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x, lambd):
    return GradReverse.apply(x, float(lambd))


def _finite(t, what, step):
    if not bool(torch.isfinite(t).all()):
        raise FloatingPointError(f'non-finite {what} at step {step}')


class Data:
    """Window-normalised arrays and torch tensors of one split (labelled source, T_adapt, T_eval)."""

    def __init__(self, cs, seed):
        self.known = list(cs.known)
        self.n_known = len(self.known)
        lab = cs.lab_idx
        self.X_lab = DC.window_norm(cs.X_src[lab])
        self.y_lab = np.array([self.known.index(int(c)) for c in cs.y_src[lab]], np.int64)
        self.X_ad = DC.window_norm(cs.X_adapt)
        self.X_ev = DC.window_norm(cs.X_eval)
        self.mu, self.sd = spec_stats(np.concatenate([self.X_lab, self.X_ad]))
        self.XL = torch.tensor(self.X_lab, device=DEVICE)
        self.YL = torch.tensor(self.y_lab, device=DEVICE)
        self.XT = torch.tensor(self.X_ad, device=DEVICE)
        self.g = torch.Generator(device=DEVICE).manual_seed(seed + 10000)     # batch generator (as baselines_da1._prepare)
        self.cls_idx = [torch.as_tensor(np.where(self.y_lab == c)[0], device=DEVICE) for c in range(self.n_known)]

    def src_batch(self, n, balanced=False):
        if balanced:                                   # DANCE class_balance: equal number per known class
            per = n // self.n_known
            idx = torch.cat([ix[torch.randint(0, len(ix), (per,), device=DEVICE, generator=self.g)] for ix in self.cls_idx])
        else:
            idx = torch.randint(0, len(self.y_lab), (n,), device=DEVICE, generator=self.g)
        return self.XL[idx], self.YL[idx]

    def tgt_batch(self, n):
        idx = torch.randint(0, len(self.X_ad), (n,), device=DEVICE, generator=self.g)
        return self.XT[idx]


def make_opt(params, steps, lr=1e-3, wd=1e-4):
    opt = torch.optim.Adam(params, lr, weight_decay=wd)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)


@torch.no_grad()
def apply_eval(fn, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        out.append(fn(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=DEVICE)))
    return [torch.cat([o[j] for o in out]).double().cpu().numpy() for j in range(len(out[0]))]


def k3_rule(F_ad, rej_ad, F_ev, rej_ev, pred_ev_known, known, seed):
    """register_cmp_v1 3.4 (same rule, k = 3): k-means on the L2-normalised features of the rejected T_adapt windows,
    rejected T_eval windows -> nearest centre."""
    lab_k, info = DC.kmeans_unknown(F_ad[rej_ad], F_ev[rej_ev], k=K_UNK, seed=seed)
    final = np.asarray(known)[pred_ev_known].astype(np.int64)
    final[rej_ev] = UNKNOWN_BASE + lab_k
    return final, K_UNK, info['status']


def _log_every(step, steps, every=1000):
    return (step + 1) % every == 0 or step + 1 == steps


# ----------------------------------------------------------------------------- OSBP
@dataclass
class OsbpConfig:
    steps: int = 10000              # register 3.1 (paper: 500 epochs on Office; fixed iteration budget here)
    bs: int = 32                    # trainer_osda.py line 13: batch 32 source + 32 target
    t: float = 0.5                  # trainer_osda.py line 126: target 0.5
    lambd: float = 1.0              # trainer_osda.py lines 121-122: p = 1.0; C.set_lambda(p) (constant)
    hidden: int = 100               # paper section 4.1: 100 hidden units (AlexNet / VGG path, basenet.py 20-81)


class OsbpNet(nn.Module):
    """G = SpecEnc + Linear(64,100)-BN-ReLU-Dropout + Linear(100,100)-BN-ReLU-Dropout (ResBase pattern, basenet.py 108-147,
    unit size 100); C = single Linear(100, K+1) (ResClassifier, basenet.py 150-164), GRL at the classifier input."""

    def __init__(self, D, hidden, n_known):
        super().__init__()
        self.enc = SpecEnc(D.XL.shape[1], D.mu, D.sd)
        self.g = nn.Sequential(nn.Linear(64, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.5),
                               nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.5))
        self.c = nn.Linear(hidden, n_known + 1)

    def feat(self, x):
        return self.g(self.enc(x))


def run_osbp(cs, seed, cfg, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = Data(cs, seed)
    K = D.n_known
    net = OsbpNet(D, cfg.hidden, K).to(DEVICE)
    opt, sch = make_opt(net.parameters(), cfg.steps)
    log(f'[osbp] {cs.name} seed={seed} n_lab={len(D.y_lab)} n_adapt={len(D.X_ad)} steps={cfg.steps} bs={cfg.bs}+{cfg.bs}')
    t0 = time.time()
    for step in range(cfg.steps):
        net.train()
        xs, ys = D.src_batch(cfg.bs)
        xt = D.tgt_batch(cfg.bs)
        xs, xt = vectorized_aug(xs, WEAK_P), vectorized_aug(xt, WEAK_P)
        loss_s = F.cross_entropy(net.c(net.feat(xs)), ys)                     # over K+1 logits, y in 0..K-1
        out_t = F.softmax(net.c(grad_reverse(net.feat(xt), cfg.lambd)), 1)
        p_unk = out_t[:, K]
        # utils/utils.py bce_loss on [p_known, p_unk] with target t (both columns); p_known = 1 - p_unk
        loss_t = -(cfg.t * torch.log(p_unk + 1e-6) + (1 - cfg.t) * torch.log(1 - p_unk + 1e-6)).mean()
        loss = loss_s + loss_t                         # C: Ls + Ladv; G (through the GRL): Ls - Ladv
        _finite(loss, 'loss', step)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if _log_every(step, cfg.steps):
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss):.4f} ls={float(loss_s):.4f} ladv={float(loss_t):.4f} '
                f'p_unk_t={float(p_unk.mean()):.3f} ({time.time() - t0:.0f}s)')
    net.eval()
    fn = lambda x: (net.feat(x), net.c(net.feat(x)))
    F_ad, L_ad = apply_eval(fn, D.X_ad)
    F_ev, L_ev = apply_eval(fn, D.X_ev)
    for a in (F_ad, F_ev, L_ad, L_ev):
        if not np.isfinite(a).all():
            raise FloatingPointError('non-finite OSBP output')
    p_ad, p_ev = L_ad.argmax(1), L_ev.argmax(1)                               # trainer_osda.py 152-183: argmax over K+1
    rej_ad, rej_ev = p_ad == K, p_ev == K
    final, n_unk, status = k3_rule(F_ad, rej_ad, F_ev, rej_ev, np.minimum(p_ev, K - 1), D.known, seed)
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()), steps=cfg.steps)
    return final, n_unk, status, extra, None


# ----------------------------------------------------------------------------- DANN + entropy threshold
@dataclass
class DannConfig:
    steps: int = 10000              # DANCE common setup: 10,000 iterations (train_dance.py, configs *_ODA.yaml)
    bs: int = 36                    # DANCE batch 36 per domain, class-balanced source (get_loader.py 19-25)
    gamma: float = 10.0             # Ganin 2015: lambda_p = 2 / (1 + exp(-10 p)) - 1 (CDAN calc_coeff alpha = 10)
    bottleneck: int = 256           # Ganin Office / CDAN: 256-d bottleneck
    disc_hidden: int = 1024         # CDAN AdversarialNetwork 1024-1024-1, ReLU + Dropout 0.5


class DannNet(nn.Module):
    def __init__(self, D, cfg, n_known):
        super().__init__()
        self.enc = SpecEnc(D.XL.shape[1], D.mu, D.sd)
        self.b = nn.Sequential(nn.Linear(64, cfg.bottleneck), nn.BatchNorm1d(cfg.bottleneck), nn.ReLU())
        self.c = nn.Linear(cfg.bottleneck, n_known)
        h = cfg.disc_hidden
        self.d = nn.Sequential(nn.Linear(cfg.bottleneck, h), nn.ReLU(), nn.Dropout(0.5),
                               nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.5), nn.Linear(h, 1))

    def feat(self, x):
        return self.b(self.enc(x))


def run_dann(cs, seed, cfg, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = Data(cs, seed)
    K = D.n_known
    rho = math.log(K) / 2.0                         # DANCE eval.py 6-45 with thr = ln(|Cs|)/2 (configs *_ODA.yaml)
    net = DannNet(D, cfg, K).to(DEVICE)
    opt, sch = make_opt(net.parameters(), cfg.steps)
    log(f'[dann] {cs.name} seed={seed} n_lab={len(D.y_lab)} n_adapt={len(D.X_ad)} steps={cfg.steps} rho={rho:.4f}')
    t0 = time.time()
    for step in range(cfg.steps):
        net.train()
        p = step / cfg.steps
        lam = 2.0 / (1.0 + math.exp(-cfg.gamma * p)) - 1.0
        xs, ys = D.src_batch(cfg.bs, balanced=True)
        xt = D.tgt_batch(cfg.bs)
        xs, xt = vectorized_aug(xs, WEAK_P), vectorized_aug(xt, WEAK_P)
        fs, ft = net.feat(xs), net.feat(xt)
        loss_c = F.cross_entropy(net.c(fs), ys)
        dl = net.d(grad_reverse(torch.cat([fs, ft]), lam)).squeeze(1)
        dy = torch.cat([torch.ones(len(fs), device=DEVICE), torch.zeros(len(ft), device=DEVICE)])
        loss_d = F.binary_cross_entropy_with_logits(dl, dy)
        loss = loss_c + loss_d
        _finite(loss, 'loss', step)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if _log_every(step, cfg.steps):
            log(f'  step {step + 1}/{cfg.steps} loss={float(loss):.4f} lc={float(loss_c):.4f} ld={float(loss_d):.4f} '
                f'lambda={lam:.3f} ({time.time() - t0:.0f}s)')
    net.eval()
    fn = lambda x: (net.feat(x), F.softmax(net.c(net.feat(x)), 1))
    F_ad, P_ad = apply_eval(fn, D.X_ad)
    F_ev, P_ev = apply_eval(fn, D.X_ev)
    for a in (F_ad, F_ev, P_ad, P_ev):
        if not np.isfinite(a).all():
            raise FloatingPointError('non-finite DANN output')
    ent = lambda P: -(P * np.log(np.maximum(P, 1e-300))).sum(1)
    rej_ad, rej_ev = ent(P_ad) > rho, ent(P_ev) > rho                          # eval.py: pred[entr > threshold] = unknown
    final, n_unk, status = k3_rule(F_ad, rej_ad, F_ev, rej_ev, P_ev.argmax(1), D.known, seed)
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()), steps=cfg.steps, rho=rho)
    return final, n_unk, status, extra, None


# ----------------------------------------------------------------------------- DCC
@dataclass
class DccConfig:
    stop_steps: int = 3000          # office.yaml / oh.yaml stop_steps
    stage_size: int = 200           # re-clustering period
    warmup_steps: int = 400         # oh.yaml warmup True, warmup_steps 400 (no pretrained backbone, register 3.3)
    batch_size: int = 36            # plain source batch
    num_pclass_cdd: int = 15        # register 3.3: each matched class once, 15 + 15 per class (official 10 x 3 = 30 + 30)
    num_sample_t: int = 10          # office.yaml num_sample (target cluster-aware batch: 10 cluster slots ...)
    num_pclass_t: int = 3           # ... x num_pclass 3 windows)
    min_cluster: int = 3            # target_filtering: a common cluster needs > num_pclass (office.yaml 3) windows
    k_min: int = 2                  # register 3.3: K = 2 .. 10 step 1 (official interval 2, max_search 3)
    k_max: int = 10
    interval: int = 1
    drop: int = 4                   # drop_stop / drop 4 / drop_con True
    fix_n: int = 2                  # search_stop: freeze K after 2 equal rounds (fix_k(center_history, 2))
    t: float = 0.1                  # prototype regulariser temperature
    lamb: float = 0.1               # CDD weight
    gm: float = 3.0                 # ExpWeight gamma
    exp_max_iter: int = 5000        # ExpWeight max_iter (hard-coded 5000 in dcc1_trainer.py line 7)
    feat_dim: int = 256


class DccNet(nn.Module):
    """model/res50.py CLS: Linear(d, 256) -> BatchNorm1d(256) = bottleneck (no ReLU), then Linear(256, num_classes)."""

    def __init__(self, D, cfg, n_known):
        super().__init__()
        self.enc = SpecEnc(D.XL.shape[1], D.mu, D.sd)
        self.b = nn.Sequential(nn.Linear(64, cfg.feat_dim), nn.BatchNorm1d(cfg.feat_dim))
        self.c = nn.Linear(cfg.feat_dim, n_known)

    def forward(self, x):
        neck = self.b(self.enc(x))
        return neck, self.c(neck)


def cdd_loss(fs, ft, nums, num_classes, kernel_num=5, kernel_mul=2.0):
    """utils/cdd.py CDD(1, (5,5), (2,2), num_classes).forward([fs], [ft], nums, nums)['cdd'] for one layer.
    fs, ft: (sum(nums), d) bottleneck features ordered class by class."""
    C = len(nums)
    d_ss = torch.cdist(fs, fs) ** 2
    d_tt = torch.cdist(ft, ft) ** 2
    d_st = torch.cdist(fs, ft) ** 2
    off = np.concatenate([[0], np.cumsum(nums)]).astype(int)
    sl = [slice(off[c], off[c + 1]) for c in range(C)]

    def kern(dist, gamma):
        base = gamma / (kernel_mul ** (kernel_num // 2))
        g = torch.stack([base * kernel_mul ** i for i in range(kernel_num)])
        g = torch.where(g < 1e-5, torch.full_like(g, 1e-5), g).detach()
        r = dist.unsqueeze(0) / g.view(-1, *([1] * dist.dim()))
        r = torch.clamp(r, 1e-5, 1e5)           # cdd.py: values > 1e5 -> 1e5, < 1e-5 -> 1e-5 (masks are detached)
        return torch.exp(-r).sum(0)

    mmd = torch.zeros(C, C, device=fs.device)
    for a in range(C):
        for b in range(C):
            pss, ptt, pst = d_ss[sl[a], sl[a]], d_tt[sl[b], sl[b]], d_st[sl[a], sl[b]]
            ns, nt = pss.shape[0], ptt.shape[0]
            N = ns * ns + nt * nt + 2 * ns * nt - ns - nt
            gamma = (pss.sum() + ptt.sum() + 2 * pst.sum()).detach() / N   # gamma_estimation uses .item()
            mmd[a, b] = kern(pss, gamma).mean() + kern(ptt, gamma).mean() - 2 * kern(pst, gamma).mean()
    intra = torch.diag(mmd).sum() / num_classes
    if num_classes == 1 or C == 1:
        return intra
    inter = (mmd.sum() - torch.diag(mmd).sum()) / (num_classes * (num_classes - 1))
    return intra - inter


class Memory:
    """utils/joint_memory.py Memory (joint = False): target prototypes, similarity-weighted EMA, CE over prototypes / t."""

    def __init__(self, centers):
        self.memory = F.normalize(torch.as_tensor(centers, dtype=torch.float32, device=DEVICE), dim=-1)

    def update(self, feat, label):
        feat = feat.detach()
        K = self.memory.shape[0]
        bc = torch.zeros_like(self.memory)
        flags = torch.zeros(K, 1, device=DEVICE)
        for i in range(K):
            m = label == i
            if m.sum() == 0:
                continue
            bc[i] = F.normalize(feat[m].sum(0), dim=-1)
            flags[i] = 1.0
        w = (self.memory * bc).sum(-1, keepdim=True)
        w = 1 - (1 - w) * flags
        self.memory = F.normalize(w * self.memory + (1 - w) * bc, dim=-1)

    def loss(self, feat, label, t):
        feat = F.normalize(feat, dim=-1)
        self.update(feat, label)
        return F.cross_entropy(feat @ self.memory.t() / t, label)


def exp_weight(step, gamma, max_iter):
    return float(math.exp(-gamma * (max_iter - step) / max_iter))


def consensus_score(t_feats, t_codes, t_centers, s_feats, s_labels, s_centers):
    """dcc1_trainer.py consensus_score: cycle-consistent (mutual nearest) source-centre / cluster-centre pairs; score = mean
    over pairs of (p_j2i + p_i2j) / 2. No pair -> score 0 (official divides by zero; register 3.3)."""
    sc, tc = F.normalize(s_centers, dim=-1), F.normalize(t_centers, dim=-1)
    sim = sc @ tc.t()
    s_index, t_index = sim.argmax(1), sim.argmax(0)
    inter = [(i, int(s_index[i])) for i in range(len(s_index)) if int(t_index[int(s_index[i])]) == i]
    scores = []
    for i, j in inter:
        si, tj = s_feats[s_labels == i], t_feats[t_codes == j]
        p_i2j = float(((si @ tc.t()).argmax(-1) == j).float().mean())
        p_j2i = float(((tj @ sc.t()).argmax(-1) == i).float().mean())
        scores.append((p_j2i + p_i2j) / 2)
    return (float(np.mean(scores)) if scores else 0.0), inter


def detect_continuous_drop(scores, n, con=True):
    if len(scores) < n:
        return False
    s = scores[-n:]
    flag = sum(1 for i in range(1, n) if s[-i] <= s[-(i + 1)]) if con else sum(1 for v in s if v <= s[-n])
    return flag >= n - 1


def fix_k(hist, n):
    return len(hist) >= n and all(h == hist[-n] for h in hist[-n:])


def run_dcc(cs, seed, cfg, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = Data(cs, seed)
    K_src = D.n_known
    rng = np.random.default_rng(seed)               # class-aware samplers (official np.random.choice)
    net = DccNet(D, cfg, K_src).to(DEVICE)
    opt, sch = make_opt(net.parameters(), cfg.stop_steps)
    st = dict(memory=None, mapping={}, codes=None, K=None, hist=[], rounds=[])
    log(f'[dcc] {cs.name} seed={seed} n_lab={len(D.y_lab)} n_adapt={len(D.X_ad)} steps={cfg.stop_steps} '
        f'warmup={cfg.warmup_steps} K search {cfg.k_min}..{cfg.k_max}')

    def gather():
        net.eval()
        fs, = apply_eval(lambda x: (net(x)[0],), D.X_lab)
        ft, = apply_eval(lambda x: (net(x)[0],), D.X_ad)
        net.train()
        if not (np.isfinite(fs).all() and np.isfinite(ft).all()):
            raise FloatingPointError('non-finite DCC feature')
        fs = F.normalize(torch.tensor(fs, dtype=torch.float32), dim=-1)
        ft = F.normalize(torch.tensor(ft, dtype=torch.float32), dim=-1)
        s_lab = torch.as_tensor(D.y_lab)
        sc = torch.stack([F.normalize(fs[s_lab == c].mean(0), dim=-1) for c in range(K_src)])
        return fs, s_lab, sc, ft

    def kmeans(ft, k, init=None):
        km = KMeans(n_clusters=k, n_init=10, random_state=0) if init is None else \
            KMeans(n_clusters=k, init=init, n_init=1, random_state=0)
        km.fit(ft.numpy().astype(np.float64))
        return torch.tensor(km.cluster_centers_, dtype=torch.float32), torch.as_tensor(km.labels_, dtype=torch.long)

    def re_cluster(step):
        fs, s_lab, sc, ft = gather()
        if fix_k(st['hist'], cfg.fix_n):            # K frozen: k-means warm-started from the memory bank
            K = st['K']
            tcen, codes = kmeans(ft, K, init=st['memory'].memory.cpu().numpy().astype(np.float64))
            score, inter = consensus_score(ft, codes, tcen, fs, s_lab, sc)
            searched = None
        else:
            best, bestK, his, memo = 0.0, None, [], {}
            K = cfg.k_min
            while K <= cfg.k_max:
                tcen, codes = kmeans(ft, K)
                score, inter = consensus_score(ft, codes, tcen, fs, s_lab, sc)
                memo[K] = (tcen, codes, score, inter)
                if score > best:
                    best, bestK = score, K
                his.append(score)
                if detect_continuous_drop(his, cfg.drop, True):
                    bestK = K - cfg.interval * (cfg.drop - 1)
                    break
                K += cfg.interval
            if bestK is None:                       # every candidate scored 0 (no cycle-consistent pair)
                bestK = cfg.k_min
            K = bestK
            tcen, codes, score, inter = memo[K]
            searched = {int(k): round(v[2], 4) for k, v in memo.items()}
        st['hist'].append(K)
        st['K'] = K
        st['memory'] = Memory(tcen)
        mapping = {}
        for i, j in inter:                          # target_filtering: drop clusters with <= num_pclass windows
            if int((codes == j).sum()) > cfg.min_cluster:
                mapping[j] = i
        st['mapping'], st['codes'] = mapping, codes.numpy()
        st['rounds'].append(dict(step=step + 1, K=K, score=round(score, 4), searched=searched,
                                 mapping={int(k): int(v) for k, v in mapping.items()},
                                 sizes=np.bincount(codes.numpy(), minlength=K).tolist()))
        log(f'  [cluster] step {step + 1}: K={K} score={score:.3f} common={st["mapping"]} '
            f'sizes={st["rounds"][-1]["sizes"]} searched={searched}')

    t0 = time.time()
    for step in range(cfg.stop_steps):
        net.train()
        opt.zero_grad()
        xs, ys = D.src_batch(cfg.batch_size)
        _, ls = net(vectorized_aug(xs, WEAK_P))
        loss1 = F.cross_entropy(ls, ys)
        _finite(loss1, 'loss', step)
        loss1.backward()
        parts = dict(s=float(loss1))
        if step + 1 > cfg.warmup_steps and st['memory'] is not None:
            # class-aware cross-domain batch on the matched common classes (each class once, register 3.3)
            if st['mapping']:
                classes = sorted(set(st['mapping'].values()))
                xs_l, ys_l, xt_l = [], [], []
                for c in classes:
                    s_pool = np.where(D.y_lab == c)[0]
                    t_pool = np.where(np.isin(st['codes'], [j for j, i in st['mapping'].items() if i == c]))[0]
                    xs_l.append(D.XL[torch.as_tensor(rng.choice(s_pool, cfg.num_pclass_cdd), device=DEVICE)])
                    ys_l.append(torch.full((cfg.num_pclass_cdd,), c, dtype=torch.long, device=DEVICE))
                    xt_l.append(D.XT[torch.as_tensor(rng.choice(t_pool, cfg.num_pclass_cdd), device=DEVICE)])
                ns, ps = net(vectorized_aug(torch.cat(xs_l), WEAK_P))
                nt, _ = net(vectorized_aug(torch.cat(xt_l), WEAK_P))
                l_cdd = cdd_loss(ns, nt, [cfg.num_pclass_cdd] * len(classes), len(classes))
                l_s2 = F.cross_entropy(ps, torch.cat(ys_l))
                loss2 = l_s2 + cfg.lamb * l_cdd
                _finite(loss2, 'loss', step)
                loss2.backward()
                parts.update(cdd=float(l_cdd), s2=float(l_s2))
            # target cluster-aware batch over all K clusters, prototype regulariser x ExpWeight
            slots = rng.integers(0, st['K'], cfg.num_sample_t)
            idx, lab = [], []
            for j in slots:
                pool = np.where(st['codes'] == j)[0]
                idx.append(rng.choice(pool, cfg.num_pclass_t)); lab += [int(j)] * cfg.num_pclass_t
            nt3, _ = net(vectorized_aug(D.XT[torch.as_tensor(np.concatenate(idx), device=DEVICE)], WEAK_P))
            l_mem = st['memory'].loss(nt3, torch.as_tensor(lab, device=DEVICE), cfg.t) * \
                exp_weight(step, cfg.gm, cfg.exp_max_iter)
            _finite(l_mem, 'loss', step)
            l_mem.backward()
            parts['mem'] = float(l_mem)
        opt.step(); sch.step()
        if step + 1 >= cfg.warmup_steps and (step + 1) % cfg.stage_size == 0:
            re_cluster(step)
        if _log_every(step, cfg.stop_steps, 500):
            log(f'  step {step + 1}/{cfg.stop_steps} loss=' + f'{sum(parts.values()):.4f} ' +
                ' '.join(f'{k}={v:.4f}' for k, v in parts.items()) + f' ({time.time() - t0:.0f}s)')
    if st['memory'] is None:                        # smoke runs shorter than the warm-up
        re_cluster(cfg.stop_steps - 1)

    # open_validate (base_trainer.py 278-359): nearest memory prototype; private -> unknown (its cluster id),
    # common -> classifier argmax. Last model, last clustering.
    net.eval()
    fn = lambda x: (net(x)[0], net(x)[1])
    N_ad, L_ad = apply_eval(fn, D.X_ad)
    N_ev, L_ev = apply_eval(fn, D.X_ev)
    for a in (N_ad, N_ev, L_ad, L_ev):
        if not np.isfinite(a).all():
            raise FloatingPointError('non-finite DCC output')
    mem = st['memory'].memory.cpu().numpy().astype(np.float64)
    l2 = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    c_ad, c_ev = (l2(N_ad) @ mem.T).argmax(1), (l2(N_ev) @ mem.T).argmax(1)
    private = [j for j in range(st['K']) if j not in st['mapping']]
    pmap = {j: q for q, j in enumerate(private)}
    rej_ad, rej_ev = np.isin(c_ad, private), np.isin(c_ev, private)
    final = np.asarray(D.known)[L_ev.argmax(1)].astype(np.int64)
    final[rej_ev] = UNKNOWN_BASE + np.array([pmap[int(j)] for j in c_ev[rej_ev]], np.int64)
    n_unk = len(private)
    f2, n2, s2 = k3_rule(N_ad, rej_ad, N_ev, rej_ev, L_ev.argmax(1), D.known, seed)
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()), steps=cfg.stop_steps,
                 final_K=int(st['K']), n_common=len(st['mapping']), n_private=n_unk,
                 rounds=str(st['rounds']))
    status = 'ok' if n_unk > 0 else 'ok_no_private_cluster'
    return final, n_unk, status, extra, {'k3': (f2, n2, s2)}
