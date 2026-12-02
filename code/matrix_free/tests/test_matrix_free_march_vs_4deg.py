#!/usr/bin/env python3
"""
Check of matrix_free/march.py against the competition's 4-degree pseudo-time solve
(code/steady_state/coupled_temperature_velocity.py: CoupledProblem, pseudo_time_solve),
which assembles the coupled Jacobian and solves each step by sparse LU.

Same state (the competition model's 4-year restart) and the same choices as the 4-degree
solver: "unsplit" tracer form, closures from frozen energies (held fixed in J), slopes held
fixed in J, no momentum advection, convective switch, salinity not an unknown. The march
starts from the 4-degree solver's steady circulation for T0.

1. One step (dtau = 0.125 yr), with the 4-degree LU as the preconditioner: GMRES converges in
   1-2 iterations, and the step equals the 4-degree LU step.
2. The same step without a preconditioner and with the column preconditioner: iterations
   (information; this is the first measure of what the preconditioner has to do).
3. Eight steps of both marches (dtau from 0.125 yr, doubling; LU preconditioner for the
   matrix-free one): the temperatures after each step agree. They are not identical: the
   4-degree solver recomputes the circulation exactly after each step, while the march
   carries u, v, p_s as unknowns, updated by the linearised step.

Needs the competition model's 4-year restart data/veros_restart/warmup_0004yr_fresh.restart.h5
(code/experiments/equilibration/make_4yr_restarts.py).

usage: python code/matrix_free/tests/test_matrix_free_march_vs_4deg.py [restart_file]
"""

import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # code/
import paths  # noqa: E402  (puts the subdirectories of code/ on the Python path)
import matrix_free.residual as mf  # noqa: E402  (before Veros: differentiable settings)
import global_4deg_no_cycle  # noqa: E402,F401  (the competition setup; selects JAX)

import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

import coupled_temperature_velocity as ctv  # noqa: E402
from build_advection_matrix import SHAPE  # noqa: E402
from matrix_free.march import YEAR, march, solve_step  # noqa: E402
from veros_model import setup_model  # noqa: E402

DEFAULT = os.path.join(paths.RESTART_DIR, "warmup_0004yr_fresh.restart.h5")
results = []


def check(name, err, tol):
    ok = bool(np.isfinite(err) and err < tol)
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {err:.2e} (tolerance {tol:.0e})", flush=True)


def lu_preconditioner(old):
    """M^-1 from the 4-degree solver's Jacobian at the same T and dtau. Its unknowns are
    T (ocean), u, v, p_s (active); its continuity rows are minus ours, and it solves
    (J - P/dtau) d = r, so M^-1 r = -(J4 - P/dtau)^-1 S r with S = -1 on continuity rows."""
    mom, oc = old.momentum, old.ocean

    def make(problem, x, dtau, scaling):
        T = np.asarray(x["temp"]).ravel()
        # the closures and the convective switch of the march at this state
        old.update_closures(T)
        old.convecting = np.asarray(problem.convecting)[..., :-1]
        kappaH = old.kappaH_closure.reshape(SHAPE).copy()
        kappaH[:, :, :-1] = np.where(old.convecting, np.maximum(kappaH[:, :, :-1], problem.kappa_conv), kappaH[:, :, :-1])
        old.kappaH = kappaH.ravel()
        old.D = ctv.vertical_diffusion_matrix(old.kappaH, mask_t=old.mask_t)
        uvw = old.velocity(T)
        mixing = old.mixing_matrices(T)
        lu = spla.splu(old.jacobian(T, uvw=uvw, mixing=mixing, dt=dtau))

        def apply(r):
            rhs = np.concatenate([
                np.asarray(r["temp"]).ravel()[oc], np.asarray(r["u"]).ravel()[mom.act_u],
                np.asarray(r["v"]).ravel()[mom.act_v], -np.asarray(r["ps"]).ravel()[mom.act_p],
            ])  # fmt: skip
            z = -lu.solve(rhs)
            out = {k: np.zeros(SHAPE) for k in ("temp", "u", "v")}
            out["ps"] = np.zeros(SHAPE[:2])
            n_t = int(oc.sum())
            out["temp"].ravel()[oc] = z[:n_t]
            out["u"].ravel()[mom.act_u] = z[n_t : n_t + mom.n_u]
            out["v"].ravel()[mom.act_v] = z[n_t + mom.n_u : n_t + mom.n_u + mom.n_v]
            out["ps"].ravel()[mom.act_p] = z[n_t + mom.n_u + mom.n_v :]
            return out

        return apply

    return make


def main():
    restart = str(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    model = setup_model("mf_march_vs4", restart, 1)
    for d in model.state.diagnostics.values():
        d.sampling_frequency = d.output_frequency = 0.0
    problem = mf.SteadyProblem(
        model, form="unsplit", closures="energies", freeze=("slopes", "closures"), nonlinear_momentum=False,
        unknowns=("temp", "u", "v", "ps"),
    )  # fmt: skip
    x = {k: np.asarray(v) for k, v in problem.state_fields().items()}
    T0 = x["temp"].copy()

    old = ctv.CoupledProblem.from_restart(restart, closures="energies")
    old.update_closures(T0.ravel())
    n_old = old.update_convection(T0.ravel())
    u, v, _, ps = old.momentum.solve(ctv.bm.density(T0.ravel(), old.S, old.mask_t))
    x.update(u=u, v=v, ps=ps)
    n_new = problem.update_convection(x)
    print(f"info: convective switch on at {n_new} interfaces (4-degree solver: {n_old} newly raised)")
    pre = lu_preconditioner(old)
    oc = problem.mask["temp"]

    # 1. one step with the LU preconditioner
    dtau = 0.125 * YEAR
    t0 = time.time()
    dx, info = solve_step(problem, x, dtau, precond=pre, rtol=1e-10, max_iter=20)
    print(f"info: LU-preconditioned step: {info['iterations']} GMRES iterations, relative residual {info['rel_residual']:.1e}, {time.time() - t0:.0f} s")
    check("1. GMRES iterations with the 4-degree LU as preconditioner", info["iterations"], 3.5)
    T = T0.ravel()
    J4 = old.jacobian(T, uvw=old.velocity(T), mixing=old.mixing_matrices(T), dt=dtau)
    R = old.residual(T)
    n_t = int(old.ocean.sum())
    dT4 = spla.spsolve(J4, np.concatenate([-R[old.ocean], np.zeros(J4.shape[0] - n_t)]))[:n_t]
    err = np.linalg.norm(dx["temp"][oc] - dT4) / np.linalg.norm(dT4)
    check("1. matrix-free step dT = 4-degree LU step (relative)", err, 1e-6)

    # 2. the same step without a preconditioner and with column solves (information)
    for name in ("none", "column"):
        _, info = solve_step(problem, x, dtau, precond=name, rtol=1e-6, max_iter=300)
        print(f"info: step dtau = 0.125 yr, preconditioner {name}: {info['iterations']} iterations, "
              f"relative residual {info['rel_residual']:.1e}, {info['wall']:.0f} s")  # fmt: skip

    # 3. eight steps of both marches
    T_norm = np.linalg.norm(T0[oc])
    old_T = []
    old2 = ctv.CoupledProblem.from_restart(restart, closures="energies")
    ctv.pseudo_time_solve(
        old2, T0.ravel(), T_norm, dt_first=0.125, growth=2.0, max_change=3.0, max_change_convecting=20.0,
        max_steps=8, log=lambda s: print("  4deg:" + s), monitor=lambda T: old_T.append(T.reshape(SHAPE).copy()) or "",
    )  # fmt: skip
    new_T = []
    problem.convecting = None
    march(
        problem, x, precond=pre, dt_first=0.125 * YEAR, growth=2.0, max_change=3.0, max_change_convecting=20.0,
        max_steps=8, rtol=1e-8, max_iter=20, log=lambda s: print("  mf:  " + s),
        callback=lambda xx, rec: new_T.append(xx["temp"].copy()),
    )  # fmt: skip
    old_T = old_T[1:]  # (the monitor is also called at the start)
    n = min(len(old_T), len(new_T))
    print(f"info: accepted steps: 4-degree {len(old_T)}, matrix-free {len(new_T)}")
    worst = 0.0
    for i in range(n):
        d = new_T[i][oc] - old_T[i][oc]
        moved = old_T[i][oc] - T0[oc]
        rel = np.linalg.norm(d) / np.linalg.norm(moved)
        worst = max(worst, rel)
        print(f"info: step {i + 1}: rms difference {np.sqrt(np.mean(d**2)):.2e} degC, max {np.abs(d).max():.2e}, "
              f"relative to the change from T0 {rel:.1e}")  # fmt: skip
    check("3. same number of accepted steps", abs(len(old_T) - len(new_T)), 0.5)
    check("3. temperatures after each step, relative to the change from T0 (worst)", worst, 1e-2)

    print("ALL PASS" if all(results) else "SOME FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
