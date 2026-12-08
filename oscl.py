# -*- coding: utf-8 -*-
"""
OSCL 复刻 v4-paper (Cheng et al., IEEE TIM 2025, "An Open-Set Semi-Supervised Contrastive Learning
for Bearing Fault Diagnosis"), 仅 CWRU。

阶段:
  pretrain  : BYOL 自监督预训练 ResNet50 (150 epoch, lr 3e-5, batch 64)
  finetune  : 冻结 ResNet50, 训练 闭集分类器 C / 投影头 g / 多二分类器 M / 开集分类器 O
              A) C 先用少量标签数据预训练 200 epoch (lr 1e-3, batch 128)
              B) 联合微调 128 epoch (lr 1e-3, 标签 batch 64, 无标签 batch 64*mu)
                 L = Ls + λmb*Lmb + λop*Lop + λui*Lui
  all       : 预训练一次 + 全部 (setting x n_labeled x seed) 微调, 并汇总

所有数据与增强都在 GPU 上完成, 不用 DataLoader 子进程, CPU 线程限制为 4。

示例 (PowerShell, 数据文件与本脚本放在同一文件夹):
  python oscl.py all --device cuda
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import copy
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)


# ----------------------------------------------------------------------------- ResNet50
# 与 torchvision.models.resnet50 结构和参数名完全一致 (可直接加载官方 ImageNet 权重), 省去 torchvision 依赖
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inp, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + idt)


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make(64, 3)
        self.layer2 = self._make(128, 4, 2)
        self.layer3 = self._make(256, 6, 2)
        self.layer4 = self._make(512, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, 1000)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make(self, planes, blocks, stride=1):
        ds = None
        if stride != 1 or self.inplanes != planes * 4:
            ds = nn.Sequential(nn.Conv2d(self.inplanes, planes * 4, 1, stride, bias=False),
                               nn.BatchNorm2d(planes * 4))
        layers = [Bottleneck(self.inplanes, planes, stride, ds)]
        self.inplanes = planes * 4
        layers += [Bottleneck(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))

K_KNOWN = 10
UNK = 10
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- utils
def tload(path, safe=True):
    if not safe:                               # 本程序自己写的断点文件 (含 numpy 随机状态)
        return torch.load(path, map_location="cpu", weights_only=False) if "weights_only" in torch.load.__code__.co_varnames else torch.load(path, map_location="cpu")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                          # 旧版 PyTorch 没有 weights_only
        return torch.load(path, map_location="cpu")


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def log(msg, fh=None):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def auroc(pos, neg):
    """P(score_pos > score_neg), 秩和法。"""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg], kind="mergesort"), kind="mergesort") + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def macro_f1(y, p, labels):
    f1s = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        d = 2 * tp + fp + fn
        f1s.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1s))


# ----------------------------------------------------------------------------- data
# v3: 协议 cwru021 = 只用 CWRU, 已知 7 类 (N,B007,B014,IR007,IR014,OR007,OR014),
#     未知 = B021/IR021/OR021 (原标签 3,6,9), 不用 MFPT。
CWRU021_KNOWN = [0, 1, 2, 4, 5, 7, 8]
CWRU021_UNKNOWN = [3, 6, 9]


def set_protocol(protocol):
    global K_KNOWN, UNK
    K_KNOWN = UNK = 7 if protocol == "cwru021" else 10


class Data:
    def __init__(self, path, device, protocol="paper"):
        d = np.load(path)
        y = d["y"].astype(np.int64)
        split = d["split"].astype(np.int64)
        keep = np.arange(len(y))
        if protocol == "cwru021":
            keep = np.where(y < 10)[0]                         # 去掉 MFPT
            remap = np.full(11, -1, np.int64)
            remap[CWRU021_KNOWN] = np.arange(7)
            remap[CWRU021_UNKNOWN] = 7
            y = remap[y]
        self.x = torch.from_numpy(d["x"][keep]).to(device)   # uint8 (N,3,64,64)
        self.y = y[keep]
        self.split = split[keep]
        self.device = device

    def idx(self, split, known_only):
        m = self.split == split
        if known_only:
            m &= self.y < K_KNOWN
        return np.where(m)[0]


# ----------------------------------------------------------------------------- GPU augmentation
def _rand(b, lo, hi, dev):
    return torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _rgb2hsv(x, eps=1e-8):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    v = maxc
    delta = maxc - minc
    s = delta / (maxc + eps)
    dc = delta + eps
    rc, gc, bc = (maxc - r) / dc, (maxc - g) / dc, (maxc - b) / dc
    h = torch.where(maxc == r, bc - gc, torch.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(delta > 0, (h / 6.0) % 1.0, torch.zeros_like(h))
    return torch.stack([h, s, v], 1)


def _hsv2rgb(x):
    h, s, v = x[:, 0], x[:, 1], x[:, 2]
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = torch.stack([v, q, p, p, t, v], 1).gather(1, i[:, None]).squeeze(1)
    g = torch.stack([t, v, v, q, p, p], 1).gather(1, i[:, None]).squeeze(1)
    b = torch.stack([p, p, t, v, v, q], 1).gather(1, i[:, None]).squeeze(1)
    return torch.stack([r, g, b], 1)


def aug_flip(x, p=0.5):
    m = torch.rand(x.shape[0], device=x.device) < p
    return torch.where(m[:, None, None, None], x.flip(-1), x)


def aug_crop_pad(x, pad=8):
    """RandomCrop(64, padding=8): 每个样本随机整数平移, 越界补 0。"""
    b, _, h, w = x.shape
    dx = torch.randint(-pad, pad + 1, (b,), device=x.device).float()
    dy = torch.randint(-pad, pad + 1, (b,), device=x.device).float()
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = 2 * dx / w
    theta[:, 1, 2] = 2 * dy / h
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def aug_color_jitter(x, p=0.8, bri=0.8, con=0.8, sat=0.8, hue=0.2):
    b, dev = x.shape[0], x.device
    m = (torch.rand(b, device=dev) < p)[:, None, None, None]
    y = x * _rand(b, 1 - bri, 1 + bri, dev)
    y = y.clamp(0, 1)
    mean = _gray(y).mean((2, 3), keepdim=True)
    y = ((y - mean) * _rand(b, 1 - con, 1 + con, dev) + mean).clamp(0, 1)
    g = _gray(y)
    y = ((y - g) * _rand(b, 1 - sat, 1 + sat, dev) + g).clamp(0, 1)
    hsv = _rgb2hsv(y)
    hsv[:, 0] = (hsv[:, 0] + _rand(b, -hue, hue, dev)[:, 0]) % 1.0
    y = _hsv2rgb(hsv).clamp(0, 1)
    return torch.where(m, y, x)


def aug_gray(x, p=0.5):
    m = (torch.rand(x.shape[0], device=x.device) < p)[:, None, None, None]
    return torch.where(m, _gray(x).expand_as(x), x)


def aug_blur(x, p=0.5, smin=1.0, smax=2.0):
    """GaussianBlur(kernel 3x3, sigma∈[1,2]), 每个样本独立 sigma。"""
    b, c, h, w = x.shape
    sig = torch.empty(b, device=x.device).uniform_(smin, smax)
    t = torch.tensor([-1.0, 0.0, 1.0], device=x.device)
    k = torch.exp(-(t[None] ** 2) / (2 * sig[:, None] ** 2))
    k = k / k.sum(1, keepdim=True)                       # (b,3)
    k = k.repeat_interleave(c, 0)                        # (b*c,3)
    y = x.reshape(1, b * c, h, w)
    y = F.pad(y, (1, 1, 1, 1), mode="reflect")
    y = F.conv2d(y, k[:, None, None, :], groups=b * c)
    y = F.conv2d(y, k[:, None, :, None], groups=b * c)
    y = y.reshape(b, c, h, w)
    m = (torch.rand(b, device=x.device) < p)[:, None, None, None]
    return torch.where(m, y, x)


def weak_aug(x):
    return aug_blur(aug_flip(x))


def strong_aug(x):
    return aug_gray(aug_color_jitter(aug_crop_pad(aug_flip(x))))


def byol_aug(x):
    return aug_blur(strong_aug(x))


class Norm(nn.Module):
    def __init__(self, imagenet):
        super().__init__()
        m, s = (IMAGENET_MEAN, IMAGENET_STD) if imagenet else ((0.5,) * 3, (0.5,) * 3)
        self.register_buffer("m", torch.tensor(m)[None, :, None, None])
        self.register_buffer("s", torch.tensor(s)[None, :, None, None])

    def forward(self, x):
        return (x - self.m) / self.s


def to_float(xu8):
    return xu8.float().div_(255.0)


# ----------------------------------------------------------------------------- models
def make_backbone(init, imagenet_path):
    net = ResNet50()
    if init == "imagenet":
        if not imagenet_path or not os.path.isfile(imagenet_path):
            raise FileNotFoundError(f"找不到 ImageNet 权重: {imagenet_path} (或改用 --init random)")
        net.load_state_dict(tload(imagenet_path))
    net.fc = nn.Identity()
    return net


def mlp(i, h, o, bn=True):
    layers = [nn.Linear(i, h)]
    if bn:
        layers.append(nn.BatchNorm1d(h))
    layers += [nn.ReLU(inplace=True), nn.Linear(h, o)]
    return nn.Sequential(*layers)


class Heads(nn.Module):
    def __init__(self, feat=2048, proj=128, k=K_KNOWN):
        super().__init__()
        self.C = mlp(feat, 256, k, bn=False)               # 闭集分类器: 2 FC
        self.g = mlp(feat, 1024, proj, bn=False)           # 投影头 g
        self.M = nn.Linear(proj, 2 * k)                    # K 个一对多二分类器
        self.O = mlp(proj, 128, k + 1, bn=False)           # 开集分类器: 2 FC, K+1 类
        self.k = k

    def mb_prob(self, z):
        """返回每个已知类的 '属于该类' 概率 o_k, 形状 (B,K)。"""
        logit = self.M(z).view(-1, 2, self.k)
        return F.softmax(logit, 1)[:, 1]


# ----------------------------------------------------------------------------- BYOL pretrain
def pretrain(args, data, out_dir, seed):
    dev = args.device
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, f"byol_backbone_seed{seed}.pt")
    if os.path.isfile(ckpt) and not args.force:
        log(f"[pretrain] 已存在, 跳过: {ckpt}")
        return ckpt
    fh = open(os.path.join(out_dir, f"pretrain_seed{seed}.log"), "a", encoding="utf-8")
    if args.pretrain_data == "all":
        pool = np.arange(len(data.y))            # 论文: 训练 + 测试 的无标签数据 (含未知类)
    else:
        pool = data.idx(0, known_only=False)     # 更严格: 只用训练集
    norm = Norm(args.init == "imagenet").to(dev)
    backbone = make_backbone(args.init, args.imagenet).to(dev)
    projector = mlp(2048, 4096, 256).to(dev)
    predictor = mlp(256, 4096, 256).to(dev)
    online = nn.Sequential(backbone, projector).to(memory_format=torch.channels_last)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    params = list(online.parameters()) + list(predictor.parameters())
    opt = torch.optim.Adam(params, lr=args.pre_lr)
    use_amp = dev.startswith("cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):          # 旧版 PyTorch (<2.3)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    bs = args.pre_bs
    steps = len(pool) // bs
    log(f"[pretrain] seed={seed} samples={len(pool)} epochs={args.pre_epochs} steps/epoch={steps} "
        f"init={args.init} lr={args.pre_lr} tau={args.ema}", fh)

    def byol_loss(p, z):
        p = F.normalize(p.float(), dim=1)
        z = F.normalize(z.float(), dim=1)
        return 2 - 2 * (p * z).sum(1)

    resume_path = ckpt + ".resume.pt"
    start_ep = 0
    if os.path.isfile(resume_path):
        st = tload(resume_path, safe=False)
        online.load_state_dict(st["online"]); target.load_state_dict(st["target"])
        predictor.load_state_dict(st["predictor"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"]); np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"])
        start_ep = int(st["epoch"])
        log(f"[pretrain] 从断点继续: 已完成 {start_ep} epoch ({resume_path})", fh)

    t_all = time.time()
    for ep in range(start_ep, args.pre_epochs):
        t0 = time.time()
        online.train(); predictor.train(); target.train()
        perm = np.random.permutation(pool)
        tot = 0.0
        for it in range(steps):
            xb = to_float(data.x[perm[it * bs:(it + 1) * bs]])
            v1 = norm(byol_aug(xb)).contiguous(memory_format=torch.channels_last)
            v2 = norm(byol_aug(xb)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                p1 = predictor(online(v1))
                p2 = predictor(online(v2))
                with torch.no_grad():
                    z1 = target(v1)
                    z2 = target(v2)
            loss = (byol_loss(p1, z2.detach()) + byol_loss(p2, z1.detach())).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                for po, pt in zip(online.parameters(), target.parameters()):
                    pt.mul_(args.ema).add_(po.detach(), alpha=1 - args.ema)
                for bo, bt in zip(online.buffers(), target.buffers()):
                    bt.copy_(bo)
            tot += loss.item()
        sec = time.time() - t0
        eta = sec * (args.pre_epochs - ep - 1) / 60
        log(f"[pretrain] ep {ep + 1}/{args.pre_epochs} loss={tot / steps:.4f} {sec:.1f}s/epoch "
            f"剩余约 {eta:.1f} min", fh)
        if (ep + 1) % args.ckpt_every == 0 and ep + 1 < args.pre_epochs:
            torch.save(dict(online=online.state_dict(), target=target.state_dict(),
                            predictor=predictor.state_dict(), opt=opt.state_dict(),
                            scaler=scaler.state_dict(), epoch=ep + 1,
                            np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()),
                       resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
    torch.save(backbone.state_dict(), ckpt)
    if os.path.isfile(resume_path):
        os.remove(resume_path)
    log(f"[pretrain] 完成 {(time.time() - t_all) / 60:.1f} min -> {ckpt}", fh)
    fh.close()
    return ckpt


# ----------------------------------------------------------------------------- finetune
@torch.no_grad()
def extract(backbone, norm, xu8, aug=None, chunk=512):
    outs = []
    for i in range(0, xu8.shape[0], chunk):
        x = to_float(xu8[i:i + chunk])
        if aug is not None:
            x = aug(x)
        x = norm(x).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            outs.append(backbone(x).float())
    return torch.cat(outs)


@torch.no_grad()
def lp_unknown(h_unl, h_lab, y_lab, k=10, seed_frac=0.02, alpha=0.99, iters=100):
    """v2 改动: 11 类标签传播, 给无标签样本一个 '未知' 判定 (训练时只用一次, 特征来自冻结的 ResNet50)。
    已知类种子 = 有标签样本; 未知类种子 = 与所有有标签样本余弦相似度最低的 seed_frac 比例无标签样本。
    在无标签+有标签样本的 kNN 图 (k 近邻, 权重 = cos^3) 上做 Zhou 标签传播, 再做类别质量归一化后取 argmax。
    返回 (每个无标签样本是否判为未知 bool, 传播得到的类别 0..K)。不使用任何真实无标签标签。
    """
    X = F.normalize(torch.cat([h_lab, h_unl]).float(), dim=1)
    nl, n = len(h_lab), len(h_lab) + len(h_unl)
    if n > 15000:
        raise SystemExit(f"--open_fix lp 需要 n*n 的相似度矩阵, n={n} 太大 (显存不够)。论文版请用 --open_fix none")
    S = X @ X.T
    S.fill_diagonal_(-1)
    val, nb = S.topk(k, dim=1)
    W = torch.zeros(n, n, device=X.device)
    W.scatter_(1, nb, val.clamp_min(0) ** 3)
    W = W + W.T
    d = W.sum(1).clamp_min(1e-12)
    Wn = W / torch.sqrt(d[:, None] * d[None, :])
    Y0 = torch.zeros(n, K_KNOWN + 1, device=X.device)
    Y0[torch.arange(nl), y_lab] = 1
    sim_lab = S[nl:, :nl].max(1)[0]
    n_seed = max(1, int(seed_frac * len(h_unl)))
    Y0[nl + sim_lab.argsort()[:n_seed], K_KNOWN] = 1
    Fm = Y0.clone()
    for _ in range(iters):
        Fm = alpha * (Wn @ Fm) + Y0
    Fm = Fm / Fm.sum(0, keepdim=True).clamp_min(1e-12)
    pred = Fm[nl:].argmax(1)
    return pred == K_KNOWN, pred


def sample_labeled(data, n_labeled, seed):
    rng = np.random.default_rng(1000 + seed)
    tr = data.idx(0, known_only=True)
    per = max(1, n_labeled // K_KNOWN)
    sel = []
    for c in range(K_KNOWN):
        ids = tr[data.y[tr] == c]
        sel.append(rng.choice(ids, min(per, len(ids)), replace=False))
    return np.concatenate(sel)


@torch.no_grad()
def evaluate(backbone, norm, heads, data, setting):
    heads.eval()
    te = data.idx(1, known_only=(setting == "closed"))
    h = extract(backbone, norm, data.x[te])
    y = data.y[te]
    pc = heads.C(h).argmax(1).cpu().numpy()
    po = heads.O(heads.g(h)).argmax(1).cpu().numpy()
    kn = y < K_KNOWN
    res = {
        "closed_acc": float((pc[kn] == y[kn]).mean() * 100),
        "closed_f1": macro_f1(y[kn], pc[kn], range(K_KNOWN)) * 100,
    }
    if setting == "open":
        unk = ~kn
        res.update({
            "open_acc": float((po == y).mean() * 100),
            "open_f1": macro_f1(y, po, range(K_KNOWN + 1)) * 100,
            # FPR: 未知类样本被判为某个已知类的比例 (论文未给定义, 这里取最常见的定义)
            "open_fpr": float((po[unk] != UNK).mean() * 100),
            # 补充: 已知类样本被拒识为未知的比例
            "open_known_rejected": float((po[kn] == UNK).mean() * 100),
            "open_known_acc": float((po[kn] == y[kn]).mean() * 100),
        })
        # 诊断: 不用 O, 直接用式 9 的未知概率 q_unk = 1 - sum(p*o) 判未知 (阈值 0.5) 及其 AUROC
        p_te = F.softmax(heads.C(h), 1)
        o_te = heads.mb_prob(heads.g(h))
        q_unk = (1 - (p_te * o_te).sum(1)).clamp(0, 1).cpu().numpy()
        res.update({
            "q_fpr": float((q_unk[unk] <= 0.5).mean() * 100),
            "q_known_rejected": float((q_unk[kn] > 0.5).mean() * 100),
            "q_auroc": auroc(q_unk[unk], q_unk[kn]) * 100,
            "q_unk_mean_unknown": float(q_unk[unk].mean()),
            "q_unk_mean_known": float(q_unk[kn].mean()),
        })
    heads.train()
    return res


def finetune(args, data, backbone_ckpt, setting, n_labeled, seed, out_dir):
    dev = args.device
    set_seed(seed)
    tag = f"{setting}_L{n_labeled}_seed{seed}"
    fh = open(os.path.join(out_dir, f"finetune_{tag}.log"), "w", encoding="utf-8")
    norm = Norm(args.init == "imagenet").to(dev)
    backbone = ResNet50()
    backbone.fc = nn.Identity()
    backbone.load_state_dict(tload(backbone_ckpt))
    backbone = backbone.to(dev).to(memory_format=torch.channels_last).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    lab = sample_labeled(data, n_labeled, seed)
    unl = data.idx(0, known_only=(setting == "closed"))     # 无标签: 训练集全部 (开集时含未知类)
    xl, yl = data.x[lab], torch.as_tensor(data.y[lab], device=dev)
    xu = data.x[unl]
    heads = Heads(k=K_KNOWN).to(dev)
    log(f"[finetune {tag}] labeled={len(lab)} unlabeled={len(unl)} "
        f"(unknown in unlabeled={int((data.y[unl] == UNK).sum())})", fh)

    # A) 闭集分类器 C 预训练 (只用标签数据, 弱增强)
    t0 = time.time()
    optC = torch.optim.Adam(heads.C.parameters(), lr=args.lr)
    for ep in range(args.c_epochs):
        perm = torch.randperm(len(lab), device=dev)
        for i in range(0, len(lab), args.c_bs):
            b = perm[i:i + args.c_bs]
            h = extract(backbone, norm, xl[b], weak_aug)
            loss = F.cross_entropy(heads.C(h), yl[b])
            optC.zero_grad(set_to_none=True)
            loss.backward()
            optC.step()
    r = evaluate(backbone, norm, heads, data, setting)
    log(f"[finetune {tag}] C 预训练完成 {time.time() - t0:.1f}s, closed_acc={r['closed_acc']:.2f}", fh)

    # v2: 标签传播给出无标签样本的 '未知' 判定 (只在开集设定下用; 闭集设定保持论文原样)
    use_lp = args.open_fix == "lp" and setting == "open"
    flag_u = torch.zeros(len(unl), dtype=torch.bool, device=dev)
    if use_lp:
        t0 = time.time()
        flag_u, _ = lp_unknown(extract(backbone, norm, xu), extract(backbone, norm, xl), yl,
                               k=args.lp_k, seed_frac=args.lp_seed_frac)
        yu_true = data.y[unl]                      # 仅用于打印诊断, 不参与训练
        fl = flag_u.cpu().numpy()
        log(f"[finetune {tag}] LP 未知判定 {time.time() - t0:.1f}s: 判为未知 {fl.sum()} 个 | "
            f"[诊断] 真未知召回={fl[yu_true == UNK].mean() * 100:.1f}% "
            f"已知被误判={fl[yu_true < K_KNOWN].mean() * 100:.2f}% "
            f"判为未知中真未知占比={(yu_true[fl] == UNK).mean() * 100 if fl.any() else 0:.1f}%", fh)

    # B) 联合微调
    opt = torch.optim.Adam(heads.parameters(), lr=args.lr)
    yu_dev = torch.as_tensor(data.y[unl], device=dev)
    B, uB = args.bs, args.bs * args.mu
    steps = args.steps_per_epoch or math.ceil(len(unl) / uB)
    t_all = time.time()
    for ep in range(args.epochs):
        t0 = time.time()
        uperm = torch.randperm(len(unl), device=dev)
        stats = np.zeros(9)
        for it in range(steps):
            bl = torch.randint(0, len(lab), (B,), device=dev)
            bu = uperm[(torch.arange(uB, device=dev) + it * uB) % len(unl)]
            h_l = extract(backbone, norm, xl[bl], weak_aug)
            h_uw = extract(backbone, norm, xu[bu], weak_aug)
            h_us = extract(backbone, norm, xu[bu], strong_aug)
            y_b = yl[bl]
            yu_b = yu_dev[bu]                       # 仅用于打印诊断, 不参与训练

            # Ls (式 7)
            Ls = F.cross_entropy(heads.C(h_l), y_b)
            # Lmb (式 8, OVA)
            logit_mb = heads.M(heads.g(h_l)).view(B, 2, K_KNOWN)
            o = F.softmax(logit_mb, 1)
            onehot = F.one_hot(y_b, K_KNOWN).float()
            l_pos = -torch.log(o[:, 1] + 1e-8)
            l_neg = -torch.log(o[:, 0] + 1e-8)
            Lmb = ((l_pos * onehot).sum(1) + (l_neg * (1 - onehot)).max(1)[0]).mean()
            if args.ova_ent > 0:
                # 检查项: OpenMatch 式 OVA 熵最小化 (无标签弱增强), 论文没有
                o_e = F.softmax(heads.M(heads.g(h_uw)).view(-1, 2, K_KNOWN), 1)
                Lmb = Lmb + args.ova_ent * (-(o_e * torch.log(o_e + 1e-8)).sum(1)).mean()
            fl_b = flag_u[bu]
            if use_lp and fl_b.any():
                # v2: LP 判为未知的无标签样本, 作为所有二分类器的负样本 (OVA 负例)
                o_u = F.softmax(heads.M(heads.g(h_uw[fl_b])).view(-1, 2, K_KNOWN), 1)
                Lmb = Lmb + (-torch.log(o_u[:, 0] + 1e-8)).mean(1).sum() / uB

            # 伪标签 (式 9), 来自弱增强
            with torch.no_grad():
                p_w = F.softmax(heads.C(h_uw), 1)
                o_w = heads.mb_prob(heads.g(h_uw))
                q_known = p_w * o_w
                conf_p, pl_p = p_w.max(1)
                if use_lp:
                    # v2: 未知/已知由 LP 决定; 已知样本的类别分布仍用论文的 p*o
                    qk = q_known / q_known.sum(1, keepdim=True).clamp_min(1e-12)
                    q = torch.cat([qk, torch.zeros_like(qk[:, :1])], 1)
                    q[fl_b] = F.one_hot(torch.full_like(pl_p[fl_b], K_KNOWN), K_KNOWN + 1).float()
                    mask_q = ((q.max(1)[0] > args.tau_q) | fl_b).float()
                    mask_p = ((conf_p > args.tau_p) & ~fl_b).float()
                else:
                    q = torch.cat([q_known, (1 - q_known.sum(1, keepdim=True)).clamp_min(0)], 1)
                    q = q / q.sum(1, keepdim=True)
                    mask_q = (q.max(1)[0] > args.tau_q).float()
                    mask_p = ((conf_p > args.tau_p) & (q[:, -1] < 0.5)).float()   # 双重过滤 F(x)

            # Lop (式 10), 强增强 -> O(g(.))
            z_us = heads.g(h_us)
            if args.detach_g_op:
                z_us = z_us.detach()                # 检查项: Lop 不回传到投影头 g (g 只由 Lmb 训练)
            logit_o = heads.O(z_us)
            Lop = (-(q * F.log_softmax(logit_o, 1)).sum(1) * mask_q).mean()
            # Lui (式 11), 强增强 -> C(.)
            Lui = (F.cross_entropy(heads.C(h_us), pl_p, reduction="none") * mask_p).mean()

            loss = Ls + args.lam_mb * Lmb + args.lam_op * Lop + args.lam_ui * Lui
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                pu = (q.argmax(1) == K_KNOWN) & (mask_q > 0)          # 被当作 "未知" 伪标签用于训练 O
                tu = yu_b == UNK
                diag = [pu[tu].float().mean().item() if tu.any() else 0.0,
                        pu[~tu].float().mean().item() if (~tu).any() else 0.0,
                        q[tu, -1].mean().item() if tu.any() else 0.0]
            stats += np.array([loss.item(), Ls.item(), Lmb.item(), Lop.item(), Lui.item(),
                               mask_p.mean().item()] + diag)
        stats /= steps
        sec = time.time() - t0
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            r = evaluate(backbone, norm, heads, data, setting)
            rs = " ".join(f"{k}={v:.2f}" for k, v in r.items())
            log(f"[finetune {tag}] ep {ep + 1}/{args.epochs} loss={stats[0]:.3f} Ls={stats[1]:.3f} "
                f"Lmb={stats[2]:.3f} Lop={stats[3]:.3f} Lui={stats[4]:.3f} mask_p={stats[5]:.2f} "
                f"[诊断 未知伪标签: 真未知中={stats[6] * 100:.1f}% 已知中={stats[7] * 100:.2f}% 真未知q_unk均值={stats[8]:.2f}] "
                f"{sec:.1f}s/epoch | {rs}", fh)
    total = time.time() - t_all
    r = evaluate(backbone, norm, heads, data, setting)       # 取最后一个 epoch, 不在测试集上挑模型
    r.update(dict(setting=setting, n_labeled=n_labeled, seed=seed, finetune_sec=round(total, 1)))
    log(f"[finetune {tag}] 最终: {json.dumps(r, ensure_ascii=False)}", fh)
    fh.close()
    return r


# ----------------------------------------------------------------------------- summary
PAPER_REF = {
    # 论文表 II (CWRU, OSCL 闭集 Acc/F1) 与表 III (CWRU, 开集 Acc/F1/FPR)
    ("closed", 10): "论文 Acc 97.26 F1 97.05 (BYOL 基线 93.30)",
    ("closed", 50): "论文 Acc 97.28 F1 97.02",
    ("closed", 100): "论文 Acc 97.49 F1 97.25",
    ("closed", 150): "论文 Acc 97.42 F1 97.18",
    ("closed", 250): "论文 Acc 97.44 F1 97.20",
    ("closed", 500): "论文 Acc 99.12 F1 99.03",
    ("closed", 2000): "论文 Acc 99.37 F1 99.30",
    ("open", 10): "论文 Acc 93.0 F1 86.9 FPR 2.9",
    ("open", 50): "论文 Acc 92.8 F1 85.9 FPR 2.7",
    ("open", 100): "论文 Acc 93.3 F1 87.0 FPR 2.8",
    ("open", 150): "论文 Acc 93.8 F1 87.6 FPR 2.7",
    ("open", 250): "论文 Acc 96.7 F1 97.3 FPR 1.3",
    ("open", 500): "论文 Acc 99.1 F1 99.1 FPR 0.0",
}


def summarize(csv_path, out_txt, use_ref=True):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    groups = {}
    for r in rows:
        groups.setdefault((r["setting"], int(r["n_labeled"])), []).append(r)
    lines = []
    for (s, n), rs in sorted(groups.items()):
        keys = ["closed_acc", "closed_f1"] + (["open_acc", "open_f1", "open_fpr", "open_known_rejected"]
                                              if s == "open" else [])
        parts = []
        for k in keys:
            v = np.array([float(r[k]) for r in rs])
            parts.append(f"{k}={v.mean():.2f}±{v.std():.2f}")
        ref = PAPER_REF.get((s, n), "") if use_ref else ""
        lines.append(f"{s:6s} L={n:<5d} n_seed={len(rs)}  " + "  ".join(parts) + (f"   [{ref}]" if ref else ""))
    txt = "\n".join(lines)
    open(out_txt, "w", encoding="utf-8").write(txt + "\n")
    print(txt, flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pretrain", "finetune", "all", "summary"])
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.join(here, "cwru_oscl_v1.npz"))
    ap.add_argument("--imagenet", default=os.path.join(here, "resnet50-0676ba61.pth"))
    ap.add_argument("--init", choices=["imagenet", "random"], default="imagenet")
    ap.add_argument("--out", default="runs_oscl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="已有预训练权重也重新训练")
    # pretrain
    ap.add_argument("--pre_epochs", type=int, default=150)
    ap.add_argument("--pre_lr", type=float, default=3e-5)
    ap.add_argument("--pre_bs", type=int, default=64)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--pretrain_data", choices=["all", "train"], default="all")
    ap.add_argument("--ckpt_every", type=int, default=5, help="每 N 个预训练 epoch 存一次断点, 中断后同一命令重跑即可续训")
    ap.add_argument("--pretrain_per_seed", action="store_true",
                    help="每个 seed 单独预训练 (默认只预训练一次, 所有 seed 共用)")
    # finetune
    ap.add_argument("--settings", default="closed,open")
    ap.add_argument("--labeled", default="10,100,2000")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--c_epochs", type=int, default=200)
    ap.add_argument("--c_bs", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--mu", type=int, default=7)
    ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 = ceil(无标签数 / (bs*mu))")
    ap.add_argument("--tau_q", type=float, default=0.5)
    ap.add_argument("--tau_p", type=float, default=0.95)
    ap.add_argument("--lam_mb", type=float, default=1.0)
    ap.add_argument("--lam_op", type=float, default=1.0)
    ap.add_argument("--lam_ui", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=16)
    ap.add_argument("--open_fix", choices=["lp", "none"], default="lp",
                    help="v2: lp = 用标签传播生成未知伪标签 (默认); none = 论文原式 9 (v1 行为)")
    ap.add_argument("--lp_k", type=int, default=10)
    ap.add_argument("--ova_ent", type=float, default=0.0, help="检查项: OVA 熵最小化权重 (0 = 关闭, 论文原样)")
    ap.add_argument("--detach_g_op", action="store_true", help="检查项: Lop 不回传到投影头 g")
    ap.add_argument("--lp_seed_frac", type=float, default=0.02)
    ap.add_argument("--protocol", choices=["paper", "cwru021"], default="paper",
                    help="paper = 10 类 CWRU + MFPT 外圈作未知 (论文); cwru021 = 7 类已知, CWRU 的 021 三类作未知 (v3)")
    ap.add_argument("--backbone", default="", help="finetune 单独运行时指定预训练权重路径")
    args = ap.parse_args()
    set_protocol(args.protocol)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用, 请检查 PyTorch 是否为 CUDA 版本")
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    csv_path = os.path.join(args.out, "results.csv")
    if args.cmd == "summary":
        summarize(csv_path, os.path.join(args.out, "summary.txt"), args.protocol == "paper")
        return

    data = Data(args.data, args.device, args.protocol)
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.cmd == "pretrain":
        for s in (seeds if args.pretrain_per_seed else [0]):
            pretrain(args, data, args.out, s)
        return

    settings = args.settings.split(",")
    labeled = [int(n) for n in args.labeled.split(",")]
    fields = ["setting", "n_labeled", "seed", "closed_acc", "closed_f1", "open_acc", "open_f1",
              "open_fpr", "open_known_rejected", "open_known_acc", "q_fpr", "q_known_rejected", "q_auroc",
              "q_unk_mean_unknown", "q_unk_mean_known", "finetune_sec"]
    new = not os.path.isfile(csv_path)
    t_all = time.time()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for seed in seeds:
            if args.cmd == "finetune" and args.backbone:
                ckpt = args.backbone
            else:
                ckpt = pretrain(args, data, args.out, seed if args.pretrain_per_seed else 0)
            for s in settings:
                for n in labeled:
                    r = finetune(args, data, ckpt, s, n, seed, args.out)
                    w.writerow(r)
                    f.flush()
    log(f"全部完成, 总耗时 {(time.time() - t_all) / 60:.1f} min")
    summarize(csv_path, os.path.join(args.out, "summary.txt"), args.protocol == "paper")


if __name__ == "__main__":
    main()
