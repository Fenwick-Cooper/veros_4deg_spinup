#!/usr/bin/env python3
"""
GMRES iterations of one pseudo-time step, (P/dtau - J) dx = F(x), of the competition's
4-degree model, for a ladder of dtau and each preconditioner: the measure of what a
preconditioner leaves to do. (Adapted from veros_1deg_spinup/code/matrix_free.)

The problem is the one the competition entry solved with explicit matrices and sparse LU
(code/steady_state/coupled_temperature_velocity.py): the "unsplit" tracer form, closures from
frozen turbulence energies, isoneutral slopes and closures held fixed in J, no momentum
advection, the convective switch, salinity uniform and not an unknown. Three problems:

    tracers   T the unknown, velocities held at the state's (frozen circulation)
    coupled   T, u, v, p_s (the circulation responds within the step)
    momentum  u, v, p_s with T fixed

For "coupled" and "momentum" the velocities start from the steady circulation of the state's
density (the entry's solver did the same), unless --veros-velocities.

GMRES's relative residual is in a scaled norm whose weighting of the momentum rows changes
with dtau, so for "coupled" each step is also compared with the entry's exact step (its
assembled Jacobian solved by sparse LU, as in matrix_free/tests/test_matrix_free_march_vs_4deg.py):
err_vs_lu = |dT - dT_LU| / |dT_LU| over the ocean.

Default state: the 4-year warm-up from the competition's initial state
(data/veros_restart/warmup_0004yr_fresh.restart.h5). The entry's rounds took first pseudo-time
steps of 0.125, 2, 4 and 32 years (code/competition/competition_spin-up.py).

usage: python code/matrix_free/count_iterations.py [--restart FILE] [--problems tracers coupled]
           [--precond none column] [--dtau-days 1 30 45 360 3600 36000] [--rtol 1e-3]
           [--max-iter 200] [--out results.json]
"""

import argparse
import glob
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # code/
import paths  # noqa: E402  (puts the subdirectories of code/ on the Python path)
import matrix_free.residual as mf  # noqa: E402  (before Veros: differentiable settings)
import global_4deg_no_cycle  # noqa: E402,F401  (the competition setup; selects JAX)

import numpy as np  # noqa: E402

import coupled_temperature_velocity as ctv  # noqa: E402
from matrix_free.march import residual_norms, solve_step  # noqa: E402
from veros_model import setup_model  # noqa: E402

DEFAULT = os.path.join(paths.RESTART_DIR, "warmup_0004yr_fresh.restart.h5")
IDENTIFIER = "mf_iterations"
UNKNOWNS = {"tracers": ("temp",), "coupled": ("temp", "u", "v", "ps"), "momentum": ("u", "v", "ps")}


def steady_circulation(restart, T):
    """u, v, p_s of the steady circulation for temperature T (the entry's momentum solve)."""
    old = ctv.CoupledProblem.from_restart(restart, closures="energies")
    old.update_closures(T.ravel())
    u, v, _, ps = old.momentum.solve(ctv.bm.density(T.ravel(), old.S, old.mask_t))
    return u, v, ps


class LUReference:
    """The entry's exact pseudo-time step (P/dtau - J4) dT = R for temperature, from its
    assembled coupled Jacobian (T and the velocities, solved together by sparse LU)."""

    def __init__(self, restart, T, convecting, kappa_conv):
        import scipy.sparse.linalg as spla

        self.spla = spla
        self.old = old = ctv.CoupledProblem.from_restart(restart, closures="energies")
        self.T = T.ravel()
        old.update_closures(self.T)
        old.convecting = np.asarray(convecting)[..., :-1]
        kappaH = old.kappaH_closure.reshape(T.shape).copy()
        kappaH[:, :, :-1] = np.where(old.convecting, np.maximum(kappaH[:, :, :-1], kappa_conv), kappaH[:, :, :-1])
        old.kappaH = kappaH.ravel()
        old.D = ctv.vertical_diffusion_matrix(old.kappaH, mask_t=old.mask_t)
        self.uvw = old.velocity(self.T)
        self.mixing = old.mixing_matrices(self.T)
        self.R = old.residual(self.T)

    def step(self, dtau):
        old = self.old
        J4 = old.jacobian(self.T, uvw=self.uvw, mixing=self.mixing, dt=dtau)
        n_t = int(old.ocean.sum())
        return self.spla.spsolve(J4.tocsc(), np.concatenate([-self.R[old.ocean], np.zeros(J4.shape[0] - n_t)]))[:n_t]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restart", default=DEFAULT)
    ap.add_argument("--problems", nargs="+", default=["tracers", "coupled"], choices=sorted(UNKNOWNS))
    ap.add_argument("--precond", nargs="+", default=["none", "column"])
    ap.add_argument("--dtau-days", nargs="+", type=float, default=[1, 30, 45, 360, 3600, 36000])
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--form", default="unsplit")
    ap.add_argument("--veros-velocities", action="store_true", help="start from the restart's u, v instead of the steady circulation")
    ap.add_argument("--out", default=os.path.join(paths.INTERMEDIATE_DIR, "matrix_free", "iterations_competition.json"))
    ap.add_argument("--colours", type=int, default=3, help="horizontal probing colours per direction for the coarse level (0: exact, dense)")
    ap.add_argument("--manufactured", action="store_true",
                    help="solve for a known random correction dx_true (right-hand side (P/dtau - J) dx_true) and report its error per field")
    ap.add_argument("--no-lu", action="store_true", help="skip the comparison with the exact LU step")
    ap.add_argument("--exact-mode", default=None, help='ExactMomentum.mode for precond "exact" (e.g. ilu-dense-schur)')
    args = ap.parse_args()
    if args.exact_mode:
        from matrix_free.precondition import ExactMomentum

        ExactMomentum.mode = args.exact_mode
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model = setup_model(IDENTIFIER, args.restart, 1)
    for d in model.state.diagnostics.values():
        d.sampling_frequency = d.output_frequency = 0.0
    results = []
    for prob in args.problems:
        problem = mf.SteadyProblem(
            model, form=args.form, closures="energies", freeze=("slopes", "closures"), nonlinear_momentum=False,
            unknowns=UNKNOWNS[prob],
        )  # fmt: skip
        x = {k: np.asarray(v) for k, v in problem.state_fields().items()}
        if prob != "tracers" and not args.veros_velocities:
            x["u"], x["v"], x["ps"] = steady_circulation(args.restart, x["temp"])
        n_conv = problem.update_convection(x)
        t0 = time.time()
        F = problem.residual(x)
        norms = residual_norms(problem, F)
        n = sum(int(problem.mask[k].sum()) for k in problem.unknowns)
        print(f"--- {prob}: {n} unknowns, convective switch on at {n_conv} interfaces, residual "
              + ", ".join(f"{k} {v:.2e}" for k, v in norms.items()) + f" ({time.time() - t0:.0f} s incl. compiling)", flush=True)
        lu = None
        if args.manufactured:
            rng = np.random.default_rng(0)
            size = {"temp": 0.1, "u": 0.01, "v": 0.01, "ps": 0.1}  # degC, m/s, m^2/s^2
            dx_true = {k: np.where(problem.mask[k], rng.standard_normal(problem.mask[k].shape) * size[k], 0.0) for k in problem.unknowns}
            Jdx = {k: np.asarray(v) for k, v in problem.linearize(x)[1](dx_true).items()}
        if prob == "coupled" and not args.no_lu and args.form == "unsplit" and not args.manufactured:
            t0 = time.time()
            lu = LUReference(args.restart, x["temp"], problem.convecting, problem.kappa_conv)
            print(f"   exact LU reference set up ({time.time() - t0:.0f} s)", flush=True)
        coarse = mom = None
        if any("coarse" in pc for pc in args.precond):
            from matrix_free.coarse import Aggregation, CoarseOperator

            kinds = {next(k for k in ("coarseS", "coarseT", "coarse") if k in pc.split("+")) for pc in args.precond if "coarse" in pc}
            if len(kinds) > 1:
                raise SystemExit(f"one kind of coarse level per run, not {kinds}")
            kind = kinds.pop()
            if kind == "coarseS":
                from matrix_free.precondition import ExactMomentum, MomentumBlock

                coeffs = problem.coefficients(x)
                exact = any("exact" in pc.split("+") for pc in args.precond)
                mom = ExactMomentum(problem, x, coeffs, log=print) if exact else MomentumBlock(problem, x, coeffs)
            agg = Aggregation(problem, fields=("temp",) if kind != "coarse" else None)
            coarse = CoarseOperator(problem, x, agg=agg, log=print, momentum=mom, colours=args.colours)
            for days in (1, 360, 36000):
                print(f"   check: assembled coarse operator vs P^T A P, dtau {days} d: {coarse.check(days * 86400.0):.1e}", flush=True)
        patches = None
        if any({"schur", "patch"} & set(pc.split("+")) for pc in args.precond):
            from matrix_free.coarse import make_slave
            from matrix_free.march import Packer, Scaling
            from matrix_free.patches import PatchSmoother

            has_velocity = "u" in problem.unknowns
            if mom is None and has_velocity:
                from matrix_free.precondition import ExactMomentum

                mom = ExactMomentum(problem, x, problem.coefficients(x), log=print)
            pk, sc1 = Packer(problem), Scaling(problem, 1.0)
            _, Jx = problem.linearize(x)

            def Jt(y):
                return pk.pack(Jx(pk.unpack(y, sc1.c)), sc1.w)

            if has_velocity:  # tracer patches of the operator with the velocities slaved to the tracers
                slave = make_slave(problem, Jt, mom)
                op = lambda y: Jt(y + slave(y))  # noqa: E731
            else:  # tracers only: nothing to slave
                op = Jt
            patches = PatchSmoother(problem, x, Jx=Jx, log=print, fields=("temp",), op=op, dtype=np.float64)
            print(f"   check: tracer Schur patch matrices vs the slaved operator: {patches.check():.1e}", flush=True)
        for days in args.dtau_days:
            dT_lu = None
            if lu is not None:
                t0 = time.time()
                dT_lu = lu.step(days * 86400.0)
                print(f"   exact LU step, dtau {days:.0f} d: {time.time() - t0:.1f} s, max|dT| {np.abs(dT_lu).max():.3f}", flush=True)
            if args.manufactured:
                F = {k: (dx_true[k] / (days * 86400.0) if k in ("temp", "salt") else 0.0) - Jdx[k] for k in problem.unknowns}
            for pc in args.precond:
                dx, info = solve_step(
                    problem, x, days * 86400.0, precond=pc, rtol=args.rtol, max_iter=args.max_iter, F=F, coarse=coarse,
                    momentum=mom if mom is not None and ("exact" in pc.split("+")) == (type(mom).__name__ == "ExactMomentum") else None,
                    patches=patches,
                )  # fmt: skip
                mT = problem.mask["temp"]
                max_dT = float(np.abs(np.asarray(dx["temp"])[mT]).max()) if "temp" in dx else float("nan")
                rec = {
                    "problem": prob, "precond": pc, "dtau_days": days, "iterations": info["iterations"],
                    "rel_residual": info["rel_residual"], "wall_s": round(info["wall"], 1),
                    "max_dT": max_dT, "setup_s": round(info.get("setup", 0.0), 1),
                    "err_vs_lu": (float(np.linalg.norm(np.asarray(dx["temp"])[mT] - dT_lu) / np.linalg.norm(dT_lu))
                                  if dT_lu is not None else None),
                    "history": [float(h) for h in info["history"]],
                }  # fmt: skip
                if args.manufactured:
                    rec["err_true"] = {k: float(np.linalg.norm(np.asarray(dx[k])[problem.mask[k]] - dx_true[k][problem.mask[k]])
                                                / np.linalg.norm(dx_true[k][problem.mask[k]])) for k in problem.unknowns}
                results.append(rec)
                print(f"{prob:8s} dtau {days:9.0f} d  {pc:16s}: {info['iterations']:4d} its, rel {info['rel_residual']:.1e}, "
                      f"{info['wall']:6.0f} s (setup {info.get('setup', 0.0):.0f} s), max|dT| {rec['max_dT']:.3f}"
                      + (f", err vs LU {rec['err_vs_lu']:.1e}" if dT_lu is not None else "")
                      + ("".join(f", err {k} {v:.1e}" for k, v in rec["err_true"].items()) if args.manufactured else ""), flush=True)  # fmt: skip
                with open(args.out, "w") as f:
                    json.dump({"restart": args.restart, "rtol": args.rtol, "max_iter": args.max_iter, "form": args.form, "results": results}, f, indent=1)
    for f in glob.glob(os.path.join(paths.VEROS_RUN_DIR, f"{IDENTIFIER}.*.nc")):
        os.remove(f)


if __name__ == "__main__":
    main()
