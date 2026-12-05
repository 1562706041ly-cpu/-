"""cmp-cs-v1 runner: one baseline x one split x one seed -> runs_cmp/<tag>/pred_cmp.npz (+ run_info.json).

  python cmp_run.py --method {e0p,ovanet,mfcl} --data <dir>/cs_C1_folda_f16.npz --seed 0 --tag CMP_E0P_C1a_s0
        [--device cuda] [--smoke-steps 40] [--out-root runs_cmp]

e0p    : converts the split to the da-v2 npz layout (cmp_cache/), runs m2_paderborn_kr_cmp.py (Bg4 + --use-adapt,
         --lab-key train_lab_src, --save-feat-all) as a child process with the same python, then converts its native
         output (raw_V) and the k = 3 secondary rule (k-means on the features of the rejected T_adapt windows).
ovanet : baselines_da1.run_ovanet unchanged; the labelled sample is the split's lab_src (see _fixed_labels).
mfcl   : mfcl_port.run_mfcl.
No metric is computed here: the evaluator runs later in the sandbox on pred_cmp.npz.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['e0p', 'ovanet', 'mfcl'])
ap.add_argument('--data', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--device', default=os.environ.get('PUMP_DEVICE', 'cuda'))
ap.add_argument('--smoke-steps', type=int, default=0, help='N > 0: tiny schedule (gate / smoke only, results meaningless)')
ap.add_argument('--out-root', default=str(HERE / 'runs_cmp'))
args = ap.parse_args()
os.environ['PUMP_DEVICE'] = args.device

import numpy as np                       # noqa: E402
import cs_adapter as CA                  # noqa: E402

# Bg4 command line (code-da-v1 README, A1 section 3) + E0' options (--use-adapt, --eval-part T_eval)
BG4 = ['--known', '0,1', '--unknown', '2,3,4', '--steps', '1500', '--warmup', '300', '--sup-steps', '600',
       '--k-score', 'denergy', '--energy-T', '0.05', '--unk-init', 'kr', '--known-subcenters', '2', '--guard-expand', '0.2',
       '--label-balance-key', 'train_installation', '--label-record-key', 'train_measurement',
       '--record-key', 'train_installation', '--refresh-every', '300', '--gate-gamma', '2',
       '--input', 'spec', '--norm', 'window',
       '--mode', 'generic', '--contrast', 'plain', '--vmd-bank', 'none', '--known-guard', '0.4',
       '--guard-group-key', 'train_installation']
E0P_EXTRA = ['--use-adapt', '--eval-part', 'T_eval', '--lab-key', 'train_lab_src', '--save-feat-all']


def log(msg):
    print(msg, flush=True)


def run_e0p(cs, out_dir):
    cache = HERE / 'cmp_cache'
    cache.mkdir(exist_ok=True)
    npz = cache / f'{cs.name}_e0.npz'
    CA.write_e0_npz(cs, npz)
    rp = HERE / 'runs_paderborn' / args.tag
    if rp.exists():                                   # left over from an interrupted attempt: keep it for audit
        stale = HERE / 'runs_paderborn' / '_stale'
        stale.mkdir(parents=True, exist_ok=True)
        dst = stale / f'{args.tag}_{time.strftime("%Y%m%d%H%M%S")}'
        shutil.move(str(rp), str(dst))
        log(f'[e0p] moved stale folder {rp} -> {dst}')
    cmd = [sys.executable, str(HERE / 'm2_paderborn_kr_cmp.py'), '--data', str(npz)] + BG4 + E0P_EXTRA + \
          ['--device', args.device, '--tag', args.tag, '--seeds', str(args.seed)]
    env = dict(os.environ)
    if args.smoke_steps > 0:
        n = int(args.smoke_steps)
        i = cmd.index('--steps'); cmd[i + 1] = str(n)
        i = cmd.index('--warmup'); cmd[i + 1] = str(max(1, n // 4))
        i = cmd.index('--sup-steps'); cmd[i + 1] = str(n)
        i = cmd.index('--refresh-every'); cmd[i + 1] = str(max(1, n // 4))
    log('[e0p] ' + ' '.join(cmd))
    r = subprocess.run(cmd, cwd=str(HERE), env=env)
    if r.returncode != 0:
        raise RuntimeError(f'm2_paderborn_kr_cmp.py exit code {r.returncode}')
    pr = np.load(str(rp / f'pred_PADERBORN_seed{args.seed}.npz'), allow_pickle=False)
    ft = np.load(str(rp / f'feat_gcd_PADERBORN_seed{args.seed}.npz'), allow_pickle=False)
    raw_V = np.asarray(pr['raw_V'], np.int64)
    if len(raw_V) != len(cs.y_eval) or not np.array_equal(np.asarray(pr['yv']), cs.y_eval):
        raise RuntimeError('E0p T_eval order differs from the split file')
    n_known = len(cs.known)
    final = CA.raw_to_final(raw_V, n_known, cs.known)
    n_unk = int(max(raw_V.max() - n_known + 1, 3))          # Bg4: 3 unknown centres (len(--unknown))
    # secondary rule: k = 3 on the features of the T_adapt windows E0' rejects (last n_adapt rows of FU), T_eval rejected
    # -> nearest centre (da_common.kmeans_unknown, L2-normalised)
    import da_common as DC
    FU, pu, FV = np.asarray(ft['FU']), np.asarray(ft['pu']), np.asarray(ft['FV'])
    n_ad = int(cs.ad.sum())
    if not np.array_equal(np.asarray(ft['yu'])[-n_ad:], cs.y_adapt):
        raise RuntimeError('E0p T_adapt rows are not the last rows of FU')
    rej_ad = pu[-n_ad:] >= n_known
    rej_ev = raw_V >= n_known
    lab_k, info = DC.kmeans_unknown(FU[-n_ad:][rej_ad], FV[rej_ev], k=3, seed=args.seed)
    f2 = final.copy()
    f2[rej_ev] = CA.UNKNOWN_BASE + lab_k
    extra = dict(n_adapt_rejected=int(rej_ad.sum()), n_eval_rejected=int(rej_ev.sum()))
    return final, n_unk, 'ok', extra, {'k3': (f2, 3, info['status'])}


def _fixed_labels(lab_idx):
    """OVANet: da_common.balanced_labels is still called (same rng consumption as the da-v2 port), but the labelled
    sample is replaced by the split's lab_src rows."""
    import da_common as DC
    orig = DC.balanced_labels

    def patched(rng, known, G, Rk, y_src):
        orig(rng, known, G, Rk, y_src)
        return np.asarray(lab_idx, dtype=int)
    DC.balanced_labels = patched


def run_ovanet(cs, out_dir):
    import baselines_da1 as BL
    _fixed_labels(cs.lab_idx)
    bundle = CA.ovanet_bundle(cs)
    if args.smoke_steps > 0:
        cfg = BL.BaseConfig.smoke('ovanet', args.smoke_steps)
    else:
        cfg = BL.BaseConfig(method='ovanet', steps=1500, warmup=0)
    res, art = BL.run_ovanet(bundle, cfg, args.seed, log)
    if res['labeled_idx'] != cs.lab_idx.tolist():
        raise RuntimeError('OVANet labelled set is not lab_src')
    raw = np.asarray(art['raw_eval']['rule_kmeans'], np.int64)
    info = res['da_v2']['rule_kmeans']['info']
    final = CA.raw_to_final(raw, len(cs.known), cs.known)
    extra = dict(n_adapt_rejected=res['da_v2']['n_adapt_rejected'], n_eval_rejected=res['da_v2']['n_eval_rejected'],
                 steps=cfg.steps)
    return final, 3, info['status'], extra, None


def run_mfcl_(cs, out_dir):
    import mfcl_port as MP
    cfg = MP.MfclConfig.smoke(args.smoke_steps) if args.smoke_steps > 0 else MP.MfclConfig()
    final, n_unk, status, extra = MP.run_mfcl(cs, args.seed, cfg, log)
    return final, n_unk, status, extra, None


def main():
    t0 = time.time()
    out_dir = Path(args.out_root) / args.tag
    if (out_dir / 'pred_cmp.npz').exists():
        raise FileExistsError(f'{out_dir} already finished; choose another tag')
    import da_common as DC
    import torch
    torch.set_num_threads(max(1, min(2, int(os.environ.get('OMP_NUM_THREADS', '2')))))
    code = {p.name: DC.sha256_file(p) for p in sorted(HERE.glob('*.py'))}
    log('[code] ' + ' '.join(f'{k}={v[:12]}' for k, v in code.items()))
    cs = CA.CsSplit(args.data)
    log(f'[data] {cs.summary()}')
    fn = {'e0p': run_e0p, 'ovanet': run_ovanet, 'mfcl': run_mfcl_}[args.method]
    final, n_unk, status, extra, secondary = fn(cs, out_dir)
    sec = time.time() - t0
    extra = dict(extra or {}, seconds=sec)
    CA.write_pred(out_dir, cs, args.method, args.seed, final, n_unk, status, extra, secondary)
    info = dict(method=args.method, tag=args.tag, seed=args.seed, data=str(args.data), data_sha256=DC.sha256_file(args.data),
                smoke_steps=args.smoke_steps, device=args.device, seconds=sec, clu_status=status,
                code_sha256=code, python=sys.version, platform=platform.platform(),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                extra={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in extra.items()})
    import sklearn
    import scipy
    info.update(sklearn=sklearn.__version__, scipy=scipy.__version__)
    if torch.cuda.is_available() and args.device == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
        info['gpu_peak_mem_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    with open(out_dir / 'run_info.json', 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)
    log(f'[DONE] {args.tag} method={args.method} seconds={sec:.1f}')


if __name__ == '__main__':
    main()
