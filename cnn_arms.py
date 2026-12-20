"""cnn-enc (register_cnn.md): supervised / pseudo-label-supervised 1-D CNN encoders + the frozen cluster-level decision.
Encoder = SpecEnc (log spectrum + 1-D CNN, 64-d; the encoder of the deep baselines), input = per-window z-scored raw
windows (4 x 2048), training augmentation WEAK_P (the baselines' training augmentation), active only in train mode.
Arms (decision = method_v1_full, frozen; representation z~ = per-domain standardised, de-shifted, L2 encoder output):
  CE    : SpecEnc + Linear(64, 2), cross-entropy on the labelled source windows, 1500 steps, 32 per class per batch,
          Adam 1e-3 / wd 1e-4; decision on z~.
  PLz   : method v2's training scheme (v41: teacher = method v1 on x~, 3 rounds x 1000 steps, weighted SupCon tau 0.1,
          32 labelled source per class + 128 selected T_adapt, confidence >= median) with SpecEnc instead of the MLP;
          decision and next pseudo-labels on z~ only.
  PLcat : as PLz, decision on r = L2([L2(x~), L2(z~)]) (= method v2 with the MLP replaced by the CNN).
The frozen modules (v40, v41, v33, v34) are imported read-only; v41.train_round / supcon / confidence are used as is.
"""
import os, sys, time
import numpy as np
sys.dont_write_bytecode = True
for p in ('/projects/sandbox/v41r-cs', '/projects/sandbox/confirm75', '/projects/sandbox/feat-cs-v1'):
    sys.path.insert(0, p)
import v41                                                     # noqa: E402
from v41 import v40, v33, torch, F                             # noqa: E402
import torch.nn as nn                                          # noqa: E402
from etf_da import WEAK_P                                      # noqa: E402  (cmp-cs-v1/code, on v40's path)


class AugEnc(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        if self.training:
            x = v40.vectorized_aug(x, WEAK_P)
        return self.enc(x)


def load(sp, task):
    if task == '75':
        import run75
        d = run75.load75(sp)
        s = np.load(f'/projects/sandbox/data-cs75-v1/splits/cs75_{sp}.npz')
    else:
        d = v33.load(sp)
        s = np.load(f'/projects/sandbox/data-cs-v1/splits/cs_{sp}.npz')
    part = np.asarray(s['part_tgt'])
    Xt = np.asarray(s['X_tgt'], np.float32)
    W = dict(s=v40.zn(np.asarray(s['X_src'], np.float32)), a=v40.zn(Xt[part == 0]), e=v40.zn(Xt[part == 1]))
    assert len(W['s']) == len(d['Xs']) and len(W['a']) == len(d['Xa']) and len(W['e']) == len(d['Xe'])
    assert np.array_equal(np.asarray(s['lab_src'], bool), np.asarray(d['lab'], bool))
    return d, W


def new_enc(d, W, seed):
    torch.manual_seed(seed)
    mu, sd = v40.spec_stats(np.concatenate([W['s'][d['lab']], W['a']]))
    return AugEnc(v40.SpecEnc(4, mu, sd))


def emb3(enc, W):
    return v40.ztilde(*[v40.embed(enc, W[k]) for k in ('s', 'a', 'e')])


def arm_ce(d, W, seed, steps=1500):
    enc = new_enc(d, W, seed)
    head = nn.Linear(64, 2)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs = torch.as_tensor(W['s']); ys = torch.as_tensor(np.asarray(d['ys'], np.int64))
    idx = [torch.as_tensor(np.where(d['lab'] & (d['ys'] == c))[0]) for c in d['known']]
    g = torch.Generator().manual_seed(seed + 10000)
    for _ in range(steps):
        enc.train()
        b = torch.cat([ix[torch.randint(len(ix), (32,), generator=g)] for ix in idx])
        loss = F.cross_entropy(head(enc(Xs[b])), ys[b])
        opt.zero_grad(); loss.backward(); opt.step()
    res, _, _ = v41.method_v1_full(*emb3(enc, W), d, seed)
    return res['eval']


def arm_pl(d, W, seed, rep):
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    res0, _, info0 = v41.method_v1_full(*X3, d, seed)
    w0 = v41.confidence(X3[1], info0['cent'])
    enc = new_enc(d, W, seed)
    head = v40.proj_head()
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']), torch.as_tensor(W['a'])
    pa, w, S3 = info0['pa'], w0, X3
    rounds = []
    for rnd in range(1, v41.ROUNDS + 1):
        sel = w >= np.median(w)
        nnl = v41.nearest_label(S3[0], S3[1], d, pa)
        v41.train_round(enc, head, opt, d, Xs_t, Xa_t, pa, w, sel, nnl, False)
        Z3 = emb3(enc, W)
        S3 = v40.concat(X3, Z3) if rep == 'cat' else Z3
        res, _, info = v41.method_v1_full(*S3, d, seed)
        rounds.append(res['eval'])
        pa, w = info['pa'], v41.confidence(S3[1], info['cent'])
    return dict(final=rounds[-1], rounds=rounds, v1=res0['eval'])


def run_job(task, sp, seed):
    torch.set_num_threads(1)
    d, W = load(sp, task)
    t0 = time.time()
    out = dict(task=task, split=sp, seed=seed)
    out['CE'] = arm_ce(d, W, seed); out['t_CE'] = time.time() - t0
    r = arm_pl(d, W, seed, 'z'); out['PLz'] = r['final']; out['v1_check'] = r['v1']; out['t_PLz'] = time.time() - t0
    out['PLcat'] = arm_pl(d, W, seed, 'cat')['final']; out['t'] = time.time() - t0
    return out
