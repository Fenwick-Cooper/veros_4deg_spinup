"""Checks of common.py: snapshot/restore reproduces a run exactly; cost of a patch;
linearity of finite-difference Jacobian-vector products of the tau-day map."""
import time
import numpy as np
from common import Run

run = Run("test_common", 2000)
run.run_main(20)
snap = run.snapshot()
a = run.run_aux(5)
run.restore(snap)
b = run.run_aux(5)
print("restore reproduces 5 days exactly:", np.array_equal(a, b))

run.restore(snap)
T = run.temperature()
t = time.time(); run.set_temperature(T); print(f"patch (temperature only): {time.time() - t:.3f}s")
t = time.time(); run.run_aux(10); print(f"10 days: {time.time() - t:.3f}s")

rng = np.random.default_rng(0)
v = np.where(run.mask, rng.standard_normal(T.shape), 0.0)
v /= np.abs(v).max()
for tau in (1, 30, 360):
    run.restore(snap); run.set_temperature(T); f0 = run.run_aux(tau)
    jv = {}
    for h in (1e-4, 1e-3, 1e-2):
        run.restore(snap); run.set_temperature(T + h * v); f1 = run.run_aux(tau)
        jv[h] = ((f1 - f0) / h - v)[run.mask]
    n = np.linalg.norm(jv[1e-3])
    print(f"tau {tau:3d}: |Jv| {n:.3e} (|v| {np.linalg.norm(v[run.mask]):.1f}); rel diff h=1e-4 vs 1e-3 {np.linalg.norm(jv[1e-4]-jv[1e-3])/n:.2e}, 1e-2 vs 1e-3 {np.linalg.norm(jv[1e-2]-jv[1e-3])/n:.2e}")
