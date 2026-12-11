# -*- coding: utf-8 -*-
"""enc-img-v1: ImageNet ResNet18 + BYOL (只用无标签数据) -> 512 维嵌入 -> 冻结的方法 v1。

用法:
  python enc.py embed  --split C1_folda --epochs 0  --out runs     # A1: 不预训练
  python enc.py embed  --split C1_folda --epochs 30 --out runs     # A2: BYOL 30 epoch
  python enc.py eval   --out runs                                   # 所有嵌入 -> 方法 v1, 汇总
预训练数据 = 源域全部窗口 (不用标签) + T_adapt; 不使用 T_eval。设定见 decisions_prerun.md。
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = '/projects/sandbox/data-cs-v1/splits'
MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def log(msg, fh=None):
    line = time.strftime('[%H:%M:%S] ') + msg
    print(line, flush=True)
    if fh:
        fh.write(line + '\n'); fh.flush()


def load_images(sp, img_dir):
    im = np.load(os.path.join(img_dir, f'img_{sp}.npz'))
    part = np.load(f'{SPLIT_DIR}/cs_{sp}.npz')['part_tgt']
    return im['src'], im['tgt'], part


def backbone(weights):
    net = torchvision.models.resnet18(weights=None)
    sd = torch.load(weights, map_location='cpu', weights_only=True)
    net.load_state_dict(sd)
    net.fc = nn.Identity()
    return net


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Linear(h, o))


# ------------------------------------------------------------------ augmentation (decisions_prerun.md)
def augment(x):
    """x: (B,3,64,64) in [0,1]"""
    B, dev = x.shape[0], x.device
    # 阶次轴整体平移 ±2 格 (边缘补最近值)
    sh = torch.randint(-2, 3, (B,), device=dev)
    idx = (torch.arange(64, device=dev)[None, :] - sh[:, None]).clamp(0, 63)
    x = torch.gather(x, 3, idx[:, None, None, :].expand(B, 3, 64, 64))
    # 每个传感器带亮度偏移
    off = torch.empty(B, 1, 4, 1, device=dev).uniform_(-0.1, 0.1).repeat_interleave(16, dim=2)
    x = x + off
    # 高斯噪声
    x = x + 0.03 * torch.randn_like(x)
    # 频率遮挡 (p=0.5, 宽 0-6 格)
    w = torch.randint(0, 7, (B,), device=dev)
    st = (torch.rand(B, device=dev) * (64 - w)).long()
    col = torch.arange(64, device=dev)[None, :]
    fm = (col >= st[:, None]) & (col < (st + w)[:, None]) & (torch.rand(B, 1, device=dev) < 0.5)
    x = x.masked_fill(fm[:, None, None, :], 0.0)
    # 传感器带遮挡 (p=0.2)
    band = torch.randint(0, 4, (B,), device=dev)
    row = torch.arange(64, device=dev)[None, :] // 16
    bm = (row == band[:, None]) & (torch.rand(B, 1, device=dev) < 0.2)
    x = x.masked_fill(bm[:, None, :, None], 0.0)
    return x.clamp(0, 1)


def to_input(xu8):
    return (torch.as_tensor(xu8).float() / 255 - MEAN) / STD


def norm_in(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def embed_all(net, imgs, bs=256):
    net.eval()
    out = []
    for i in range(0, len(imgs), bs):
        out.append(net(to_input(imgs[i:i + bs])).numpy())
    return np.concatenate(out)


def byol(net, pool, epochs, seed, fh, lr=1e-4, bs=64, ema=0.99, ckpt=None):
    torch.manual_seed(seed); np.random.seed(seed)
    proj, pred = mlp(512, 1024, 128), mlp(128, 1024, 128)
    online = nn.Sequential(net, proj)
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(list(online.parameters()) + list(pred.parameters()), lr=lr)
    X = torch.as_tensor(pool).float() / 255
    steps = len(X) // bs

    def L(p, z):
        return 2 - 2 * (F.normalize(p, dim=1) * F.normalize(z, dim=1)).sum(1)

    start = 0
    if ckpt and os.path.isfile(ckpt):
        st = torch.load(ckpt, map_location='cpu', weights_only=False)
        online.load_state_dict(st['online']); target.load_state_dict(st['target']); pred.load_state_dict(st['pred'])
        opt.load_state_dict(st['opt']); torch.set_rng_state(st['rng']); start = st['epoch']
        log(f'  从断点继续: 已完成 {start} epoch', fh)
    for ep in range(start, epochs):
        t0 = time.time()
        online.train(); pred.train(); target.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for it in range(steps):
            xb = X[perm[it * bs:(it + 1) * bs]]
            v1, v2 = norm_in(augment(xb)), norm_in(augment(xb))
            p1, p2 = pred(online(v1)), pred(online(v2))
            with torch.no_grad():
                z1, z2 = target(v1), target(v2)
            loss = (L(p1, z2) + L(p2, z1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for po, pt in zip(online.parameters(), target.parameters()):
                    pt.mul_(ema).add_(po.detach(), alpha=1 - ema)
                for bo, bt in zip(online.buffers(), target.buffers()):
                    bt.copy_(bo)
            tot += loss.item()
        log(f'  BYOL ep {ep + 1}/{epochs} loss={tot / steps:.4f} {time.time() - t0:.1f}s/epoch', fh)
        if ckpt:
            torch.save(dict(online=online.state_dict(), target=target.state_dict(), pred=pred.state_dict(),
                            opt=opt.state_dict(), rng=torch.get_rng_state(), epoch=ep + 1), ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
    return net


def cmd_embed(a):
    os.makedirs(a.out, exist_ok=True)
    tag = f'ep{a.epochs}'
    path = os.path.join(a.out, f'emb_{a.split}_{tag}.npz')
    if os.path.isfile(path):
        log(f'已存在, 跳过 {path}'); return
    fh = open(os.path.join(a.out, f'log_{a.split}_{tag}.txt'), 'a', encoding='utf-8')
    src, tgt, part = load_images(a.split, a.img_dir)
    net = backbone(a.weights)
    if a.epochs > 0:
        pool = np.concatenate([src, tgt[part == 0]])            # 不含 T_eval
        log(f'[{a.split}] BYOL: {len(pool)} 张无标签图 (源域 {len(src)} + T_adapt {(part == 0).sum()})', fh)
        t0 = time.time()
        ck = os.path.join(a.out, f'ckpt_{a.split}_{tag}.pt')
        net = byol(net, pool, a.epochs, a.seed, fh, lr=a.lr, ckpt=ck)
        log(f'[{a.split}] BYOL 完成 {(time.time() - t0) / 60:.1f} min', fh)
    es, et = embed_all(net, src), embed_all(net, tgt)
    np.savez(path, src=es, tgt=et)
    if a.epochs > 0 and os.path.isfile(os.path.join(a.out, f'ckpt_{a.split}_{tag}.pt')):
        os.remove(os.path.join(a.out, f'ckpt_{a.split}_{tag}.pt'))
    log(f'[{a.split}] 嵌入 {es.shape} {et.shape} -> {path}', fh)
    fh.close()


def cmd_eval(a):
    import mv1
    rows = []
    arms = sorted({f.split('_')[-1][:-4] for f in os.listdir(a.out) if f.startswith('emb_')})
    if a.pixels:
        arms.append('pixels')
    for arm in arms:
        for sp in mv1.SPL:
            if arm == 'pixels':
                src, tgt, _ = load_images(sp, a.img_dir)
                Fs, Ft = src.reshape(len(src), -1) / 255.0, tgt.reshape(len(tgt), -1) / 255.0
            else:
                f = os.path.join(a.out, f'emb_{sp}_{arm}.npz')
                if not os.path.isfile(f):
                    continue
                z = np.load(f); Fs, Ft = z['src'], z['tgt']
            for seed in (0, 1, 2):
                r = mv1.run(sp, seed, Fs, Ft)
                rows.append(dict(arm=arm, split=sp, seed=seed, purity=r['purity'], **r['OT']))
                print(f"{arm:8s} {sp} s{seed} H={r['OT']['H']:.3f} accK={r['OT']['acc_known']:.3f} "
                      f"recU={r['OT']['rec_unknown']:.3f} cluU={r['OT']['acc_unknown_clu']:.3f} pur={r['purity']:.3f}", flush=True)
    json.dump(rows, open(os.path.join(a.out, 'results_mv1.json'), 'w'), indent=1)
    summarize(rows, a.out)


def summarize(rows, out):
    # 人工特征 = 方法 v1 冻结结果 (v34 json); 有则读入对照
    ref = {}
    rdir = '/projects/sandbox/v34-cs/runs_all'
    if os.path.isdir(rdir):
        for f in os.listdir(rdir):
            j = json.load(open(os.path.join(rdir, f)))
            ref[(j['split'], j['seed'])] = dict(j['K10']['OT']['eval'], purity=j['K10']['purity'])
    keys = ['H', 'acc_known', 'rec_unknown', 'acc_unknown_clu', 'nmi', 'purity']
    lines = ['arm      n   ' + '  '.join(f'{k:>15s}' for k in keys) + '   H>=人工(同划分同种子)']
    groups = {}
    for r in rows:
        groups.setdefault(r['arm'], []).append(r)
    if ref:
        groups = {'handcraft': [dict(arm='handcraft', split=s, seed=e, **v) for (s, e), v in sorted(ref.items())], **groups}
    for arm, rs in groups.items():
        vals = '  '.join(f"{np.mean([r[k] for r in rs]):15.3f}" for k in keys)
        win = ''
        if ref and arm != 'handcraft':
            w = [r['H'] >= ref[(r['split'], r['seed'])]['H'] for r in rs if (r['split'], r['seed']) in ref]
            win = f'   {sum(w)}/{len(w)}'
        lines.append(f'{arm:8s} {len(rs):3d} {vals}{win}')
    per = ['', '每划分 H (3 种子平均):']
    for arm, rs in groups.items():
        per.append(f'{arm:8s} ' + '  '.join(f"{sp}={np.mean([r['H'] for r in rs if r['split'] == sp]):.3f}"
                                            for sp in sorted({r['split'] for r in rs})))
    txt = '\n'.join(lines + per)
    open(os.path.join(out, 'summary_mv1.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['embed', 'eval'])
    ap.add_argument('--split', default='C1_folda')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--img_dir', default=HERE)
    ap.add_argument('--weights', default=os.path.join(HERE, 'resnet18-f37072fd.pth'))
    ap.add_argument('--pixels', action='store_true', help='附加诊断臂: 图像像素直接进入方法 v1')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    {'embed': cmd_embed, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
