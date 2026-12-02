#!/usr/bin/env python3
"""
One-off check of matrix_free/residual.py against the explicit matrices of the competition's
4-degree model (code/steady_state/coupled_temperature_velocity.py,
code/matrices/build_momentum_matrix.py, ...), each validated against Veros in code/matrices/tests.

Both are evaluated at the same state (the competition model's 4-year restart), with the same
choices: closures recomputed from the turbulence energies and held fixed in the derivative,
isoneutral slopes held fixed in the derivative, the "unsplit" tracer form (the 4-degree
matrices are unsplit), no momentum advection or metric terms, no convective switch.

1. Temperature tendency: value R(T) and derivative J_TT dT (velocities fixed), against
   (M(u) + L) T + b and (M(u) + L) dT.
2. Momentum: derivative with respect to (u, v, p_s) against the steady momentum matrix K, and
   with respect to T against PG drho/dT. (Their p_s rows are the depth-integrated divergence
   D; ours are the surface vertical velocity, which is -D.)

Needs the competition model's 4-year restart data/veros_restart/warmup_0004yr_fresh.restart.h5
(code/experiments/equilibration/make_4yr_restarts.py).

usage: python code/matrix_free/tests/test_matrix_free_vs_4deg_matrices.py [restart_file]
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # code/
import paths  # noqa: E402  (puts the subdirectories of code/ on the Python path)
import matrix_free.residual as mf  # noqa: E402  (before Veros: differentiable settings)
import global_4deg_no_cycle  # noqa: E402,F401  (the competition setup; selects JAX)

import numpy as np  # noqa: E402

import build_momentum_matrix as bm  # noqa: E402
import coupled_temperature_velocity as ctv  # noqa: E402
from build_advection_matrix import SHAPE, uvw_from_restart  # noqa: E402
from veros_model import setup_model  # noqa: E402

DEFAULT = os.path.join(paths.RESTART_DIR, "warmup_0004yr_fresh.restart.h5")
results = []


def check(name, a, b, tol):
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    err = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)
    ok = bool(np.isfinite(err) and err < tol)
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: relative difference {err:.2e} (tolerance {tol:.0e}), size {np.linalg.norm(b):.3e}")


def main():
    restart = str(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    model = setup_model("mf_vs4", restart, 1)
    for d in model.state.diagnostics.values():
        d.sampling_frequency = d.output_frequency = 0.0
    problem = mf.SteadyProblem(
        model, form="unsplit", closures="energies", freeze=("slopes", "closures"), nonlinear_momentum=False
    )
    x = problem.state_fields()
    T0 = np.asarray(x["temp"])

    old = ctv.CoupledProblem.from_restart(restart, closures="energies")
    old.update_closures(T0.ravel())
    oc = old.ocean
    uvw = tuple(uvw_from_restart(restart).reshape(3, *SHAPE))
    L, b = old.mixing_matrices(T0.ravel())
    A = old.advection(uvw) + L

    # 1. temperature
    rng = np.random.default_rng(1)
    dT = np.where(problem.mask["temp"], rng.standard_normal(SHAPE), 0.0)
    F, J = problem.jvp(x, {"temp": dT})
    check("1. temperature tendency R(T)", np.asarray(F["temp"]).ravel()[oc], (A @ T0.ravel() + b)[oc], 1e-8)
    check("1. J_TT dT (random dT)", np.asarray(J["temp"]).ravel()[oc], (A @ dT.ravel())[oc], 1e-8)

    # 2. momentum
    mom = old.momentum
    drho = bm.drho_dT(T0, old.S, old.mask_t).ravel()
    check("2. d(F_u)/dT dT = PG_u drho/dT dT", np.asarray(J["u"]).ravel()[mom.act_u], (mom.A["PG_u"] @ (drho * dT.ravel()))[mom.act_u], 1e-8)
    check("2. d(F_v)/dT dT = PG_v drho/dT dT", np.asarray(J["v"]).ravel()[mom.act_v], (mom.A["PG_v"] @ (drho * dT.ravel()))[mom.act_v], 1e-8)

    du = np.where(problem.mask["u"], rng.standard_normal(SHAPE), 0.0) * 0.01
    dv = np.where(problem.mask["v"], rng.standard_normal(SHAPE), 0.0) * 0.01
    dp = np.zeros(SHAPE[0] * SHAPE[1])
    dp[mom.act_p] = rng.standard_normal(int(mom.act_p.sum()))
    _, J = problem.jvp(x, {"u": du, "v": dv, "ps": dp.reshape(SHAPE[:2])})
    r = mom.K @ np.concatenate([du.ravel()[mom.act_u], dv.ravel()[mom.act_v], dp[mom.act_p]])
    nu, nv = mom.n_u, mom.n_v
    check("2. J_(u, v, ps) -> u rows = K", np.asarray(J["u"]).ravel()[mom.act_u], r[:nu], 1e-8)
    check("2. J_(u, v, ps) -> v rows = K", np.asarray(J["v"]).ravel()[mom.act_v], r[nu : nu + nv], 1e-8)
    check("2. J_(u, v, ps) -> ps rows = -K (continuity)", -np.asarray(J["ps"]).ravel()[mom.act_p], r[nu + nv :], 1e-8)

    print("ALL PASS" if all(results) else "SOME FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
