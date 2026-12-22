"""Environment + speed check (no result is kept): imports, CUDA, 5-step smoke of all 4 arms on one pump and one motor
unit, then the GPU time per training step (200 steps). Usage: python check_ab_gpu.py <data folder>"""
import os, sys, time, shutil, tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy, scipy, sklearn, torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      '| numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__, flush=True)
if not torch.cuda.is_available():
    sys.exit('STOP: CUDA not available')
print('gpu', torch.cuda.get_device_name(0), flush=True)
import ab_run as R, ab_frozen as AF
R.DEV = torch.device('cuda'); torch.set_num_threads(4)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
tmp = tempfile.mkdtemp()
AF.STEPS = 5
for u in ('100to50_C1_folda', '2000to3000_R2'):
    for arm in R.ARMS:
        t = time.time(); o = R.job(sys.argv[1], tmp, u, 0, arm)
        print(f'smoke {u} {arm}: ok, {time.time() - t:.1f}s', flush=True)
shutil.rmtree(tmp)
ds, d, W, v2 = R.load_unit(sys.argv[1], '100to50_C1_folda')
X3 = AF.deshift(d['Xs'], d['Xa'], d['Xe'])
_, _, info0 = AF.decide(*X3, d, 0, False)
w0 = AF.confidence(X3[1], info0['cent'])
for arm, (st, lam) in R.ARMS.items():
    enc = R.new_enc(d, W, 0, st); head = AF.proj_head().to(R.DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 1e-3, weight_decay=1e-4)
    Xs_t, Xa_t = torch.as_tensor(W['s']).cuda(), torch.as_tensor(W['a']).cuda()
    nnl = AF.nearest_label(X3[0], X3[1], d, info0['pa'])
    AF.STEPS = 200
    torch.cuda.synchronize(); t = time.time()
    R.train_round(enc, head, opt, d, Xs_t, Xa_t, info0['pa'], w0, w0 >= numpy.median(w0), nnl, lam)
    torch.cuda.synchronize(); s = (time.time() - t) / 200
    print(f'speed {arm}: {s:.4f} s/step -> about {(3000 * s + 10) / 60:.1f} min per job', flush=True)
open('check_PASS_ab.txt', 'w').write('ok\n')
print('CHECK PASSED', flush=True)
