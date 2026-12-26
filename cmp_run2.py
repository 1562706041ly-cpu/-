"""cmp-cs-v2 runner: one baseline x one split x one seed -> runs_cmp2/<tag>/pred_cmp.npz (+ run_info.json).

  python cmp_run2.py --method {osbp,dann,dcc,placlm} --data <dir>/cs_C1_folda_f16.npz --seed 0 --tag CMP2_OSBP_C1_folda_s0
        [--device cuda] [--smoke-steps 40] [--out-root runs_cmp2]

Same output format as cmp_run.py (cmp-cs-v1), written by cs_adapter.write_pred (unchanged). No metric is computed here.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['ovanet', 'dcc', 'placlm'])
ap.add_argument('--data', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--device', default=os.environ.get('PUMP_DEVICE', 'cuda'))
ap.add_argument('--smoke-steps', type=int, default=0, help='N > 0: tiny schedule (gate / smoke only, results meaningless)')
ap.add_argument('--out-root', default=str(HERE / 'runs_cmp2'))
args = ap.parse_args()
os.environ['PUMP_DEVICE'] = args.device

import numpy as np                       # noqa: E402
import cs_adapter as CA                  # noqa: E402


def log(msg):
    print(msg, flush=True)


def run_ovanet(cs, seed, smoke, log):
    """= cmp-cs-v1 cmp_run.run_ovanet (OVANet port unchanged; labelled sample = lab_src)."""
    import baselines_da1 as BL
    import da_common as DC
    orig = DC.balanced_labels

    def patched(rng, known, G, Rk, y_src):
        orig(rng, known, G, Rk, y_src)
        return np.asarray(cs.lab_idx, dtype=int)
    DC.balanced_labels = patched
    BL.OVA_KMEANS_K = len(cs.unknown)                 # k4: k-means on rejected windows with k = true number of unknown classes (2)
    bundle = CA.ovanet_bundle(cs)
    cfg = BL.BaseConfig.smoke('ovanet', smoke) if smoke > 0 else BL.BaseConfig(method='ovanet', steps=1500, warmup=0)
    res, art = BL.run_ovanet(bundle, cfg, seed, log)
    if res['labeled_idx'] != cs.lab_idx.tolist():
        raise RuntimeError('OVANet labelled set is not lab_src')
    raw = np.asarray(art['raw_eval']['rule_kmeans'], np.int64)
    final = CA.raw_to_final(raw, len(cs.known), cs.known)
    extra = dict(n_adapt_rejected=res['da_v2']['n_adapt_rejected'], n_eval_rejected=res['da_v2']['n_eval_rejected'], steps=cfg.steps)
    return final, len(cs.unknown), res['da_v2']['rule_kmeans']['info']['status'], extra, None


def config(method, smoke):
    import baselines_cmp2 as B2
    import placlm_port as PL
    if method == 'osbp':
        c = B2.OsbpConfig()
        if smoke: c.steps = smoke
    elif method == 'dann':
        c = B2.DannConfig()
        if smoke: c.steps = smoke
    elif method == 'dcc':
        c = B2.DccConfig()
        if smoke:                                        # warm-up, then two clustering rounds
            c.warmup_steps, c.stage_size, c.stop_steps = max(2, smoke // 2), max(1, smoke // 4), smoke
    else:
        c = PL.PlaConfig()
        if smoke: c.steps = smoke
    return c


def main():
    t0 = time.time()
    out_dir = Path(args.out_root) / args.tag
    if (out_dir / 'pred_cmp.npz').exists():
        raise FileExistsError(f'{out_dir} already finished; choose another tag')
    import da_common as DC
    import torch
    torch.set_num_threads(max(1, min(2, int(os.environ.get('OMP_NUM_THREADS', '2')))))
    import baselines_cmp2 as B2
    import placlm_port as PL
    code = {p.name: DC.sha256_file(p) for p in sorted(HERE.glob('*.py'))}
    log('[code] ' + ' '.join(f'{k}={v[:12]}' for k, v in code.items()))
    cs = CA.CsSplit(args.data)
    log(f'[data] {cs.summary()}')
    if args.method == 'ovanet':
        cfg = 'cmp-cs-v1 OVANet (A2 / A2.1), 1500 steps'
        final, n_unk, status, extra, secondary = run_ovanet(cs, args.seed, args.smoke_steps, log)
    else:
        cfg = config(args.method, args.smoke_steps)
        fn = {'dcc': B2.run_dcc, 'placlm': PL.run_placlm}[args.method]
        final, n_unk, status, extra, secondary = fn(cs, args.seed, cfg, log)
    log(f'[config] {cfg}')
    sec = time.time() - t0
    extra = dict(extra or {}, seconds=sec)
    CA.write_pred(out_dir, cs, args.method, args.seed, final, n_unk, status, extra, secondary)
    import sklearn
    import scipy
    info = dict(method=args.method, tag=args.tag, seed=args.seed, data=str(args.data), data_sha256=DC.sha256_file(args.data),
                smoke_steps=args.smoke_steps, device=args.device, seconds=sec, clu_status=status, config=str(cfg),
                code_sha256=code, python=sys.version, platform=platform.platform(),
                torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, sklearn=sklearn.__version__,
                scipy=scipy.__version__,
                extra={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in extra.items()})
    if torch.cuda.is_available() and args.device == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
        info['gpu_peak_mem_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    with open(out_dir / 'run_info.json', 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)
    log(f'[DONE] {args.tag} method={args.method} seconds={sec:.1f} n_eval_rejected={extra.get("n_eval_rejected")}')


if __name__ == '__main__':
    main()
