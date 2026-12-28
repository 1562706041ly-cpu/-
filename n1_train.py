"""N1 (register-n1): PG-RCL training + evaluation for one or more jobs (unit, seed, arm), arm in {B, C}.
B = group-aware NT-Xent only; C = group-aware NT-Xent + lambda * rank relation distillation.
The F0 decision is read from units_n1.npz (precomputed in the sandbox) and never recomputed."""
import argparse, json, os, sys, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.stats import rankdata
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n1_common as NC

STEPS, LR, WD = 3000, 1e-3, 1e-4
N_SRC, N_REJ, N_ACC = 64, 96, 32
TAU_C, TAU_P, TAU_D = 0.1, 0.5, 0.2
GAIN, NOISE, DROP = 0.05, 0.05, 0.1
CAL_BATCHES, LAM_MIN, LAM_MAX = 20, 0.1, 100.0
DIAG_EVERY = 50
TASKS = ('100to50', '100to75', 'motor', 'gearm', 'h40to20', 'h40to70')

# ------------------------------------------------------------------ encoder
class MSBlock(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.br = nn.ModuleList([nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(8, o), nn.GELU()) for k in (3, 7, 15)])
        s.fuse = nn.Sequential(nn.Conv1d(3 * o, o, 1), nn.GroupNorm(8, o))
        s.res = nn.Identity() if i == o else nn.Sequential(nn.Conv1d(i, o, 1), nn.GroupNorm(8, o))
    def forward(s, x):
        return F.gelu(s.fuse(torch.cat([b(x) for b in s.br], 1)) + s.res(x))

class Encoder(nn.Module):
    def __init__(s, cin):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(cin, 32, 7, padding=3), nn.GroupNorm(8, 32), nn.GELU())
        s.b1, s.b2, s.b3 = MSBlock(32, 64), MSBlock(64, 128), MSBlock(128, 128)
        s.pool, s.drop, s.fc = nn.AdaptiveAvgPool1d(8), nn.Dropout(DROP), nn.Linear(1024, 128)
        s.ckpt = False          # activation checkpointing: same math, recomputes block activations in backward (saves memory)
    def _b(s, blk, x):
        return checkpoint(blk, x, use_reentrant=False) if (s.ckpt and s.training and torch.is_grad_enabled()) else blk(x)
    def forward(s, x):
        x = F.avg_pool1d(s._b(s.b1, s._b(s.stem, x)), 2)
        x = s._b(s.b3, F.avg_pool1d(s._b(s.b2, x), 2))
        return F.normalize(s.fc(s.drop(s.pool(x).flatten(1))), dim=1)

class Head(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
    def forward(s, h): return F.normalize(s.f(h), dim=1)

# ------------------------------------------------------------------ batches
class Sampler:
    """Window ids: 0..ns-1 source, ns..ns+na-1 T_adapt. grp = F0 unknown group of rejected T_adapt windows, else -1."""
    def __init__(s, u, f, rng):
        s.ns, s.na, s.rng = len(u['pos_s']), len(u['pos_a']), rng
        rej = f['pa'] >= 100
        s.grp = np.full(s.ns + s.na, -1); s.grp[s.ns:][rej] = f['pa'][rej] - 100
        s.groups = sorted(set((f['pa'][rej] - 100).tolist()))
        s.by_g = [s.ns + np.where(rej & (f['pa'] - 100 == g))[0] for g in s.groups]
        s.acc = s.ns + np.where(~rej)[0]
        s.balanced = len(s.groups) >= 2
    def draw(s):
        r = s.rng
        src = r.choice(s.ns, N_SRC, replace=s.ns < N_SRC)
        if s.balanced:
            gi = r.integers(0, len(s.groups), N_REJ)
            rej = np.array([s.by_g[g][r.integers(0, len(s.by_g[g]))] for g in gi])
            acc = r.choice(s.acc, N_ACC, replace=len(s.acc) < N_ACC) if len(s.acc) else r.choice(s.ns + np.arange(s.na), N_ACC)
            tgt = np.concatenate([rej, acc])
        else:
            tgt = s.ns + r.choice(s.na, N_REJ + N_ACC, replace=s.na < N_REJ + N_ACC)
        return np.concatenate([src, tgt])

def augment(x, gen):
    B, C, L = x.shape
    g = 1 + (torch.rand(B, C, 1, generator=gen, device=x.device) * 2 - 1) * GAIN
    return x * g + NOISE * torch.randn(x.shape, generator=gen, device=x.device)

# ------------------------------------------------------------------ losses
def l_con(z1, z2, ids, grp):
    """group-aware NT-Xent. Negatives exclude: same window id (duplicates) and same F0 unknown group (both rejected)."""
    z = torch.cat([z1, z2]); n = len(ids); dev = z.device
    I = torch.as_tensor(np.concatenate([ids, ids]), device=dev); G = torch.as_tensor(np.concatenate([grp, grp]), device=dev)
    sim = z @ z.t() / TAU_C
    idx = torch.arange(2 * n, device=dev); pos = torch.cat([idx[n:], idx[:n]])
    excl = (I[:, None] == I[None]) | ((G[:, None] == G[None]) & (G[:, None] >= 0))
    keep = ~excl; keep[idx, pos] = True; keep[idx, idx] = False
    sim = sim.masked_fill(~keep, float('-inf'))
    return (torch.logsumexp(sim, 1) - sim[idx, pos]).mean()

def teacher(ids, grp, hand_a, ns):
    """unique rejected windows; anchor i -> candidates of other groups (>= 2); P from normalised average ranks."""
    sel = np.where(grp >= 0)[0]
    _, first = np.unique(ids[sel], return_index=True); sel = sel[np.sort(first)]
    if len(sel) < 3: return sel, None, None, 0
    A = hand_a[ids[sel] - ns]; S = A @ A.T; g = grp[sel]
    n = len(sel); P = np.zeros((n, n)); M = np.zeros((n, n), bool); valid = np.zeros(n, bool)
    for i in range(n):
        c = np.where(g != g[i])[0]
        if len(c) < 2: continue
        r = (rankdata(-S[i, c], method='average') - 1) / (len(c) - 1)
        p = np.exp(-r / TAU_P); P[i, c] = p / p.sum(); M[i, c] = True; valid[i] = True
    return sel, P, M, int(valid.sum())

def l_phys(h, sel, P, M, dev):
    if P is None or not M.any(): return None
    v = M.any(1)
    hs = h[torch.as_tensor(sel, device=dev)]
    logits = (hs @ hs.t() / TAU_D).masked_fill(~torch.as_tensor(M, device=dev), float('-inf'))
    logq = torch.log_softmax(logits[torch.as_tensor(v, device=dev)], 1)
    Pt = torch.as_tensor(P[v], dtype=torch.float32, device=dev)
    term = torch.where(Pt > 0, Pt * (torch.log(Pt.clamp_min(1e-30)) - logq), torch.zeros_like(Pt))
    return term.sum(1).mean()

# ------------------------------------------------------------------ job
def gnorm_cos(g1, g2):
    a = torch.cat([x.flatten() for x in g1]); b = torch.cat([x.flatten() for x in g2])
    na, nb = a.norm().item(), b.norm().item()
    return na, nb, (float(a @ b / (na * nb)) if na > 0 and nb > 0 else None)

def grads(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if x is None else x for x, p in zip(g, params)]

CKPT_MIN_LEN = 700          # activation checkpointing only for long spectra (L = 769, 1025); off for L = 513, 586
MAX_EXTRA_ATTEMPTS = 500    # AMP: skipped (non-finite gradient) updates are retried; at most this many extra attempts

def run_job(unit, ui, seed, arm, Z, SPEC, dev, out_dir, feat_dir, steps=STEPS, log=print, ckpt=None, progress=None, amp=True):
    t0 = time.time()
    u = NC.unit_rec(Z, unit); f = NC.f0_rec(Z, unit, seed)
    X = SPEC[u['task']]
    Xs, Xa, Xe = (torch.as_tensor(X[u[f'pos_{p}']].astype(np.float32)) for p in 'sae')
    allx = torch.cat([Xs, Xa]); mu, sd = allx.mean(0, keepdim=True), allx.std(0, unbiased=False, keepdim=True)
    sd[sd == 0] = 1
    Xall = ((allx - mu) / sd).to(dev); Xe_n = ((Xe - mu) / sd).to(dev); del allx
    ns = len(u['pos_s']); hand_a = u['hand_a'].astype(np.float64)
    use_amp = bool(amp) and dev.type == 'cuda'
    if ckpt is None: ckpt = X.shape[-1] >= CKPT_MIN_LEN
    torch.manual_seed(seed)
    enc, head = Encoder(X.shape[1]).to(dev), Head().to(dev); enc.ckpt = bool(ckpt)
    params = [p for p in enc.parameters()]
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), LR, weight_decay=WD)
    try: scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    except (AttributeError, TypeError): scaler = torch.cuda.amp.GradScaler(enabled=use_amp)   # older torch
    gen = torch.Generator(device=dev); gen.manual_seed(seed)

    def losses(ix, g_aug, half):
        """encoder forward in fp16 autocast if half; projection head and both losses always in fp32."""
        ids = ix; grp = smp.grp[ix]
        xb = Xall[torch.as_tensor(ix, device=dev)]
        x1, x2 = augment(xb, g_aug), augment(xb, g_aug)
        with torch.autocast('cuda', dtype=torch.float16, enabled=half):
            h1, h2 = enc(x1), enc(x2)
        h1, h2 = h1.float(), h2.float()
        lc = l_con(head(h1), head(h2), ids, grp)
        sel, P, M, nv = teacher(ids, grp, hand_a, ns)
        lp = l_phys(h1, sel, P, M, dev)
        return lc, lp, nv, len(np.unique(ids)) / len(ids), (0 if sel is None else len(sel))

    def ugrads(loss):
        """unscaled gradients w.r.t. encoder parameters (scaled for fp16 backward, then divided by the scale)."""
        if not use_amp: return grads(loss, params)
        sc = scaler.get_scale()
        return [g / sc for g in grads(loss * sc, params)]

    def finite(gs): return all(torch.isfinite(g).all().item() for g in gs)

    # ---- lambda calibration: full FP32 (no autocast), independent rng streams, state restored
    cal = dict(lam_raw=None, lam=0.0, n_valid=0)
    smp = Sampler(u, f, np.random.default_rng([4042, ui, seed]))
    sd_enc, sd_head = {k: v.clone() for k, v in enc.state_dict().items()}, {k: v.clone() for k, v in head.state_dict().items()}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev.type == 'cuda' else []):
        gc = torch.Generator(device=dev); gc.manual_seed(10_000 + seed)
        ratios = []
        for _ in range(CAL_BATCHES):
            lc, lp, *_ = losses(smp.draw(), gc, False)
            if lp is None: continue
            a_, b_, _ = gnorm_cos(grads(lc, params), grads(lp, params))
            if b_ > 0: ratios.append(a_ / b_)
    enc.load_state_dict(sd_enc); head.load_state_dict(sd_head); opt.zero_grad(set_to_none=True)
    if ratios:
        raw = float(np.median(ratios)); cal = dict(lam_raw=raw, lam=float(min(max(raw, LAM_MIN), LAM_MAX)), n_valid=len(ratios))
    lam = cal['lam'] if arm == 'C' else 0.0

    # ---- training: `steps` effective parameter updates (AMP-skipped updates are retried and counted)
    smp = Sampler(u, f, np.random.default_rng([4041, ui, seed]))
    curve, diag = [], []
    nz_phys, uniq, skipped, attempts, step = 0, [], 0, 0, 0
    while step < steps:
        attempts += 1
        if attempts > steps + MAX_EXTRA_ATTEMPTS: raise RuntimeError(f'too many skipped AMP updates ({skipped})')
        enc.train(); head.train()
        ix = smp.draw()
        lc, lp, nv, ufrac, nsel = losses(ix, gen, use_amp)
        loss = lc + (lam * lp if (lam > 0 and lp is not None) else 0.0)
        if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at update {step + 1}')
        nxt = step + 1; drec = None
        if nxt % DIAG_EVERY == 0 or nxt == 1:
            gl = ugrads(lc)
            if lp is not None:
                gp = ugrads(lp)
                a_, b_, c_ = gnorm_cos(gl, gp) if finite(gl) and finite(gp) else (None, None, None)
            else:
                a_, b_, c_ = (gnorm_cos(gl, gl)[0] if finite(gl) else None), None, None
            drec = dict(step=nxt, attempt=attempts, g_con=a_, g_phys=b_, cos=c_,
                        R_grad=(lam * b_ / a_ if (b_ is not None and a_) else None),
                        l_con=float(lc), l_phys=None if lp is None else float(lp), n_anchor_valid=nv, n_rej_unique=nsel,
                        uniq_frac=ufrac, scale=float(scaler.get_scale()) if use_amp else None)
        opt.zero_grad(set_to_none=True)
        sc0 = scaler.get_scale() if use_amp else None
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if use_amp and scaler.get_scale() < sc0:          # optimizer step skipped (inf / nan gradient)
            skipped += 1; continue
        step = nxt
        uniq.append(ufrac)
        if lp is not None and lp.item() > 0: nz_phys += 1
        if drec is not None: diag.append(drec)
        if progress and (step % progress == 0 or step == 1):
            el = time.time() - t0
            mem = f', GPU mem {torch.cuda.max_memory_allocated(dev) / 2 ** 20:.0f} MB' if dev.type == 'cuda' else ''
            log(f'  {unit} s{seed} {arm}: step {step}/{steps}, {el:.0f} s{mem}, skipped {skipped}', final=False)
        if step % 100 == 0:
            curve.append(dict(step=step, l_con=float(lc), l_phys=None if lp is None else float(lp)))
    # ---- embed (FP32, no autocast) + evaluate (float64, unchanged)
    enc.eval()
    with torch.no_grad():
        emb = lambda T: torch.cat([enc(T[i:i + 512]) for i in range(0, len(T), 512)]).cpu().numpy().astype(np.float64)
        Hall, He = emb(Xall), emb(Xe_n)
    Hs, Ha = Hall[:ns], Hall[ns:]
    ev, final = NC.full_eval(Hs, Ha, He, u, f, [3031, ui, seed])
    rec = dict(unit=unit, seed=seed, arm=arm, steps=steps, attempts=attempts, amp_skipped=skipped, amp=use_amp,
               ckpt=bool(ckpt), device=str(dev), lam_cal=cal, lam_used=lam, eval=ev,
               phys_nonzero_steps=nz_phys, uniq_frac_mean=float(np.mean(uniq)), balanced_batches=bool(smp.balanced),
               n_groups=len(smp.groups), curve=curve, diag=diag, seconds=round(time.time() - t0, 1),
               max_mem_mb=(round(torch.cuda.max_memory_allocated(dev) / 2 ** 20) if dev.type == 'cuda' else None))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); os.makedirs(feat_dir, exist_ok=True)
        np.savez_compressed(f'{feat_dir}/{unit}_s{seed}_{arm}.npz', Hs=Hs.astype(np.float16), Ha=Ha.astype(np.float16),
                            He=He.astype(np.float16), final=final.astype(np.int16))
        tmp = f'{out_dir}/{unit}_s{seed}_{arm}.json.tmp'
        json.dump(rec, open(tmp, 'w'), default=float); os.replace(tmp, f'{out_dir}/{unit}_s{seed}_{arm}.json')
    log(f'[done] {unit} s{seed} {arm}: {rec["seconds"]} s, lambda {lam:.3g}, max GPU mem {rec["max_mem_mb"]} MB, '
        f'AMP {use_amp}, ckpt {bool(ckpt)}, skipped updates {skipped}')
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'D:\ab\n1'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--only', default=None, help='comma list unit:seed:arm (e.g. timing jobs)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--amp', type=int, default=1, help='1 = mixed precision (register-n1 section 13)')
    ap.add_argument('--bench', type=int, default=0, help='>0: speed test only, this many steps on one unit per dataset; nothing saved')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    if a.device == 'cuda' and dev.type != 'cuda': sys.exit('STOP: CUDA not available')
    D = os.path.join(a.root, 'data'); R = os.path.join(a.root, 'runs'); FD = os.path.join(a.root, 'features')
    Z, units = NC.load_units(os.path.join(D, 'units_n1.npz'))
    SPEC = {t: np.load(os.path.join(D, f'spec_{t}_f16.npy'), mmap_mode='r') for t in TASKS}
    if a.bench:
        # FP32 reference speeds measured on the user's RTX 2060 (bench 2026-12-28, checkpointing on, steady s/step)
        REF = {'g3000to1000_G0': 0.462, '100to50_C1_folda': 0.241}
        for u in ('g3000to1000_G0', '100to50_C1_folda'):
            if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(dev)
            ts = {}
            def lg(m, final=True):
                print(m, flush=True)
                if 'step 1/' in m: ts[1] = time.time()
                if f'step {a.bench}/' in m: ts[a.bench] = time.time()
            r = run_job(u, units.index(u), 0, 'C', Z, SPEC, dev, None, None, steps=a.bench, progress=50, log=lg, amp=bool(a.amp))
            sps = (ts[a.bench] - ts[1]) / (a.bench - 1)
            print(f'[bench] {u}: {sps:.3f} s/step steady (FP32 ref {REF[u]}), speed-up x{REF[u] / sps:.2f}, '
                  f'max GPU mem {r["max_mem_mb"]} MB, AMP {r["amp"]}, ckpt {r["ckpt"]}, skipped {r["amp_skipped"]}, '
                  f'losses finite {all(np.isfinite(d["l_con"]) for d in r["diag"])}', flush=True)
        # consistency: checkpointing on vs off, same AMP setting, 50 steps (GPU kernels are not bit-deterministic)
        u = '100to50_C1_folda'
        R2 = [run_job(u, units.index(u), 0, 'C', Z, SPEC, dev, None, None, steps=50, ckpt=c, log=lambda m, final=True: None, amp=bool(a.amp)) for c in (True, False)]
        d = [abs(x['l_con'] - y['l_con']) / abs(x['l_con']) for x, y in zip(R2[0]['diag'], R2[1]['diag'])]
        print(f'[check] ckpt on vs off, 50 steps: max relative l_con difference {max(d):.2e}, lambda {R2[0]["lam_used"]:.4g} vs {R2[1]["lam_used"]:.4g}', flush=True)
        return
    jobs = [(u, s, arm) for u in units for s in (0, 1, 2) for arm in ('B', 'C')]
    if a.only:
        want = [tuple(x.split(':')) for x in a.only.split(',')]
        jobs = [(u, int(s), arm) for u, s, arm in want]
    todo = [j for j in jobs if not os.path.exists(os.path.join(R, f'{j[0]}_s{j[1]}_{j[2]}.json'))]
    print(f'device {dev}; jobs {len(jobs)}, to do {len(todo)}', flush=True)
    t0 = time.time()
    for k, (u, s, arm) in enumerate(todo, 1):
        if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(dev)
        run_job(u, units.index(u), s, arm, Z, SPEC, dev, R, FD, progress=500, amp=bool(a.amp),
                log=lambda m, final=True: print(f'{k}/{len(todo)} {m}  (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True))
    print('all done', flush=True)

if __name__ == '__main__':
    main()
