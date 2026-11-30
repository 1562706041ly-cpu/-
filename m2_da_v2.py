"""da-v2 runner: E2, E3, E4 (etf_da.py) and the baselines TRAILER, NCDLR, OVANet (baselines_da1.py).

Writes <out-root>/<tag>/results_exp2.json with the layout of m2_paderborn_kr.py (top key PADERBORN_seed<N>), so
summarize_da1.py style readers work. Default out-root = runs_paderborn next to this script.
The unchanged m2_paderborn_kr.py / kr_modules.py / gpu_runtime.py are imported or run, never edited.

Example (CPU smoke):
  PUMP_DEVICE=cpu python m2_da_v2.py --data C1_fold1.npz --method e4 --tag smoke --seeds 0 --smoke-steps 40 \
      --vmd-bank pool_vmd.npy --device cpu --out-root /tmp/smoke
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='v2 split npz (train_*, val_*, val_part, *_pool_index)')
ap.add_argument('--method', required=True, choices=['e2', 'e3', 'e4', 'trailer', 'ncdlr', 'ovanet'])
ap.add_argument('--tag', required=True)
ap.add_argument('--seeds', default='0')
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--smoke-steps', type=int, default=0, help='N > 0: tiny schedule of N steps (smoke tests only; results meaningless)')
ap.add_argument('--tau', type=float, default=None)
ap.add_argument('--gamma', type=float, default=None)
ap.add_argument('--q-hi', type=float, default=None, help='percent, default 5')
ap.add_argument('--q-lo', type=float, default=None, help='percent, default 1')
ap.add_argument('--hparams', default=None, help="hparams_E4.json / hparams_TRAILER.json; its 'selected' values are used unless overridden on the CLI")
ap.add_argument('--vmd-bank', default=None, help='pool-level VMD bank .npy (+ .json manifest); required for e3, e4')
ap.add_argument('--vmd-sha-prefix', default=None, help='expected start of the bank sha256 (e.g. 0170fc64)')
ap.add_argument('--eval-part', choices=['T_eval'], default='T_eval')
ap.add_argument('--device', default=os.environ.get('PUMP_DEVICE', 'cuda'))
ap.add_argument('--known', default='0,1')
ap.add_argument('--unknown', default='2,3,4')
ap.add_argument('--pseudo-target', type=int, default=None, choices=[0, 1],
                help='selection runs: use run r of the pseudo-target builder (A2.1 section 7) on the TRAIN rows of --data')
ap.add_argument('--out-root', default=None, help='output root (default: runs_paderborn next to this script)')
args = ap.parse_args()

os.environ['PUMP_DEVICE'] = args.device
out_root = Path(args.out_root) if args.out_root else HERE / 'runs_paderborn'
out_dir = out_root / args.tag
if (out_dir / 'results_exp2.json').exists():
    raise FileExistsError(f'results already exist for tag {args.tag}; choose a new --tag')

import numpy as np                      # noqa: E402  (after PUMP_DEVICE is set)
import da_common as DC                  # noqa: E402


def hparams_from(args):
    hp = dict(tau=0.1, gamma=0.1, q_hi=5.0, q_lo=1.0)
    if args.method == 'trailer':
        hp['tau'] = 0.3                 # official CIFAR-10 value; real runs must come from hparams_TRAILER.json (checked in main)
    if args.hparams:
        doc = json.loads(Path(args.hparams).read_text(encoding='utf-8'))
        if doc.get('smoke') and args.smoke_steps <= 0:
            raise SystemExit(f'{args.hparams} is a smoke file (smoke is true); real runs need the real selection')
        sel = doc['selected']
        hp.update({k: float(v) for k, v in sel.items() if k in hp})
    for k in hp:
        v = getattr(args, k)
        if v is not None:
            hp[k] = float(v)
    return hp


def main():
    known = tuple(int(v) for v in args.known.split(',') if v.strip())
    unknown = tuple(int(v) for v in args.unknown.split(',') if v.strip())
    hp = hparams_from(args)
    if args.method == 'trailer' and args.smoke_steps <= 0 and not (args.hparams or args.tau is not None):
        raise SystemExit('--method trailer needs --hparams hparams_TRAILER.json (or --tau) for a real run')
    if args.method in ('e2', 'e3', 'e4') and args.smoke_steps <= 0 and not (
            args.hparams or any(getattr(args, k) is not None for k in ('tau', 'gamma', 'q_hi', 'q_lo'))):
        raise SystemExit(f'--method {args.method} needs --hparams hparams_E4.json (or explicit --tau/--gamma/--q-hi/--q-lo) for a real run; '
                         'built-in defaults are for smoke runs only')
    if args.method in ('trailer', 'ncdlr', 'ovanet'):
        hp = {'tau': hp['tau']} if args.method == 'trailer' else {}
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    need_vmd = args.method in ('e3', 'e4')
    print('[code] ' + ' '.join(f'{k}={v[:12]}' for k, v in DC.code_hashes(HERE).items()), flush=True)
    vmd = None
    if args.vmd_bank and need_vmd:
        import etf_da
        vmd = etf_da.VmdBank(args.vmd_bank, args.vmd_sha_prefix)
        print(f'[vmd] bank {Path(args.vmd_bank).name} sha256={vmd.sha256[:16]}.. shape={vmd.arr.shape}', flush=True)
    elif need_vmd:
        raise SystemExit(f'--vmd-bank is required for --method {args.method}')

    data = Path(args.data)
    if args.pseudo_target is not None:
        bundle = DC.bundle_from_pseudo(data, args.pseudo_target, known, need_pool=need_vmd)
    else:
        bundle = DC.bundle_from_npz(data, known, unknown, need_pool=need_vmd)
    print(f'[data] {bundle.name}: n_src={bundle.n_src} n_adapt={bundle.n_adapt} eval_part={bundle.eval_part}', flush=True)

    allres = {}
    for seed in seeds:
        key = f'PADERBORN_seed{seed}'
        t = time.time()
        if args.method in ('e2', 'e3', 'e4'):
            import etf_da
            if args.smoke_steps > 0:
                cfg = etf_da.EtfConfig.smoke(args.method, args.smoke_steps, **hp)
            else:
                cfg = etf_da.EtfConfig(method=args.method, steps=args.steps, **hp)
            res, _ = etf_da.run_etf(bundle, cfg, seed, vmd)
        else:
            import baselines_da1
            res, _ = baselines_da1.run_baseline(args.method, bundle, args, hp, seed, None)   # baselines use neither bank nor Chapter 3 module
        res.setdefault('da_v2', {})['cli_args'] = vars(args)
        allres[key] = res
        DC.write_results(out_dir, allres, HERE)
        op = res['openset']['V']
        print(key, f'{time.time() - t:.0f}s', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in op.items() if k in ('known_acc', 'unk_recall', 'H', 'n_pred_unknown')}, flush=True)


if __name__ == '__main__':
    main()
