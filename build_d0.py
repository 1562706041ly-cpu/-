"""Sandbox: labelled-source hand features (deshifted X3, v1 space) per unit, the only hand input D0 needs besides units_n1.npz."""
import sys, io, contextlib, numpy as np
sys.path[:0] = ['/projects/sandbox/n1/code', '/projects/sandbox/m1', '/projects/sandbox/ac-dev', '/projects/sandbox/mcc5', '/projects/sandbox/motor', '/projects/sandbox/hust', '/projects/sandbox/feat-cs-v1']
import n1_common as NC
with contextlib.redirect_stdout(io.StringIO()):
    import run_m1 as M
    from common_ac import v33
z, units = NC.load_units('/projects/sandbox/n1/data/units_n1.npz')
out = {}
for u in units:
    with contextlib.redirect_stdout(io.StringIO()): d = M.load(u)
    X3 = v33.deshift(d['Xs'], d['Xa'], d['Xe'])
    assert np.allclose(X3[1].astype(np.float32), z[f'{u}|hand_a'])
    out[f'{u}|hand_slab'] = X3[0][d['lab']].astype(np.float32); out[f'{u}|ys_lab'] = d['ys'][d['lab']]
np.savez_compressed('/projects/sandbox/d0/data/units_d0.npz', units=np.array(units), **out)
print('ok', len(units))
