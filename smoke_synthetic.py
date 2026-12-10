"""Synthetic smoke tests for v41.py (no real data evaluated)."""
import sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/projects/sandbox/v41-cs')
import v41  # noqa: E402
from v41 import torch  # noqa: E402

torch.set_num_threads(1)

# 1. supcon vs naive loop
torch.manual_seed(0)
n = 12
h = torch.randn(n, 32)
y = torch.tensor([0, 0, 1, 1, 2, 3, 0, 1, 4, 4, 5, 2])
a = torch.rand(n) + 0.1
beta = 1 + (torch.rand(n, n) > 0.5).float()
z = torch.nn.functional.normalize(h, dim=1)
s = (z @ z.t()).numpy() / v41.TAU
num, den = 0.0, 0.0
for i in range(n):
    P = [p for p in range(n) if p != i and y[p] == y[i]]
    if not P:
        continue
    D = sum(beta[i, k].item() * np.exp(s[i, k]) for k in range(n) if k != i)
    li = -np.mean([np.log(np.exp(s[i, p]) / D) for p in P])
    num += a[i].item() * li
    den += a[i].item()
ref = num / den
got = v41.supcon(h, y, a, beta).item()
print('supcon naive', ref, 'vectorised', got)
assert abs(ref - got) < 1e-4

# 2. pl_metrics / agreement on a toy case
ya = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4])
pa = np.array([0, 1, 1, 100, 100, 100, 101, 0, 102])
m = v41.pl_metrics(pa, ya, [0, 1], [2, 3, 4])
print('pl_metrics', m)
assert abs(m['acc_open'] - 6 / 9) < 1e-12 and abs(m['acc_hung'] - 6 / 9) < 1e-12
ag = v41.agreement(pa, np.array([0, 1, 1, 105, 105, 105, 104, 0, 104]))
print('agreement', ag)
assert ag['open'] == 1.0 and abs(ag['matched'] - 8 / 9) < 1e-12

# 3. full job on synthetic data with the real shapes (C1_folda-like), 20 steps per round
rng = np.random.default_rng(0)
M = rng.normal(0, 1, (5, 222))
shift = rng.normal(0, 0.5, 222)
def gen(ny, sh):
    return np.stack([M[c] + sh + rng.normal(0, 1.5, 222) for c in ny])
ys = rng.integers(0, 5, 2240); ys[:96] = np.repeat([0, 1], 48)
lab = np.zeros(2240, bool); lab[:96] = True
ys[96:] = rng.integers(0, 2, 2144)          # source: known classes only
ya, ye = rng.integers(0, 5, 1371), rng.integers(0, 5, 869)
d = dict(Xs=gen(ys, 0), Xa=gen(ya, shift), Xe=gen(ye, shift), ys=ys, lab=lab, ya=ya, ye=ye, known=[0, 1], unknown=[2, 3, 4])
for k in ('Xs', 'Xa', 'Xe'):
    d[k] = (d[k] - d[k].mean(0)) / d[k].std(0)
out, preds = v41.run_job('SYNTH', 0, d=d, steps=20)
for arm in v41.ARMS:
    r = out[arm]['rounds']
    print(arm, 'H per round', [round(out['round0']['eval']['H'], 3)] + [round(x['eval']['H'], 3) for x in r],
          'PL acc_open', [round(out['round0']['pl_all']['acc_open'], 3)] + [round(x['pl_all']['acc_open'], 3) for x in r],
          'loss', [round(c[0], 3) for c in out[arm]['loss']], [round(c[-1], 3) for c in out[arm]['loss']],
          'agree_prev', [x['agree_prev'] for x in r][0])
    assert len(r) == 3 and all(len(c) == 20 for c in out[arm]['loss'])
print('round0 check', out['round0_check'], 'n_sel', out['round0']['n_sel'], 't', {k: round(v, 2) for k, v in out['t'].items()})
print('SMOKE OK')
