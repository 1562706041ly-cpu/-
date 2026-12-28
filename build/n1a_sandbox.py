"""Sandbox: F0 and N1-A (untrained OS+EOS, float16 and float32) on the delivered package; precision rule check."""
import os, sys, io, contextlib, json, glob
import numpy as np
sys.dont_write_bytecode = True
sys.path[:0] = ['/projects/sandbox/n1/code']
import n1_common as NC
z, units = NC.load_units('/projects/sandbox/n1/data/units_n1.npz')
S16 = {t: np.load(f'/projects/sandbox/n1/data/spec_{t}_f16.npy') for t in ('100to50', '100to75', 'motor', 'gearm', 'h40to20', 'h40to70')}
S32 = {t: np.load(f'/projects/sandbox/n1/build/spec_{t}_f32.npy') for t in S16}
OUT = '/projects/sandbox/n1/build/base'; os.makedirs(OUT, exist_ok=True)

def job(ui_unit):
    ui, unit = ui_unit
    u = NC.unit_rec(z, unit); res = {}
    for seed in (0, 1, 2):
        f = NC.f0_rec(z, unit, seed)
        # F0 in hand space: recompute merge, must equal delivered final
        hs = None
        o = {}
        V16, V32 = NC.oe_views(S16[u['task']], u), NC.oe_views(S32[u['task']], u)
        f16, n16, r16 = NC.merge_in(V16[0], V16[1], u, f); f32, n32, r32 = NC.merge_in(V32[0], V32[1], u, f)
        o['N1A'] = NC.evaluate(f16, n16, u); o['N1A']['scale'] = NC.scale_diag(V16[0], V16[1], u, f, r16)
        o['N1A']['auroc_cross'] = NC.auroc_cross(V16[1], u, f, [3031, ui, seed])
        o['N1A_f32'] = NC.evaluate(f32, n32, u)
        o['f16_equals_f32_final'] = bool(np.array_equal(f16, f32))
        res[seed] = o
    return unit, res

if __name__ == '__main__':
    import time; t0 = time.time(); R = {}
    for a in enumerate(units):
        k, v = job(a); R[k] = v; print(k, f'{time.time() - t0:.0f}s', flush=True)
    json.dump(R, open(f'{OUT}/n1a.json', 'w'), default=float)
    print('runs where f16 final != f32 final:', sum(not R[u][s]['f16_equals_f32_final'] for u in R for s in R[u]), 'of', 3 * len(R))
