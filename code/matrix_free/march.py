"""
The leap: march the steady-state equations of residual.py towards a steady state with
linearly implicit (backward-Euler) pseudo-time steps, solved by preconditioned GMRES,

    (P / dtau - J) dx = F(x),      x <- x + dx,

P = 1 on the tracer rows and 0 on the momentum rows, so the velocities and the surface
pressure stay the steady circulation of the current density (as in the 4-degree solver).
Short steps follow the physical adjustment; as dtau grows the step becomes Newton's method.
dtau starts at dt_first and is multiplied by `growth` after each accepted step; a step that
changes a temperature by more than max_change (degC) is rejected and retried with half the
dtau (cells next to an interface where the convective switch is on may change by up to
max_change_convecting; salinity by up to max_change_salt). The convective switch is
re-evaluated before every step. This is the 4-degree pseudo_time_solve
(veros_4deg_spinup/code/coupled_temperature_velocity.py) with the sparse LU replaced by GMRES.

Scaled variables. GMRES minimises the 2-norm of the residual, so the unknowns and equations
are put on comparable scales first: unknowns in units of COLUMN_SCALE (1 degC, 0.1 g/kg,
1 cm/s, 1 m^2/s^2), tracer rows multiplied by dtau / (column scale) (the row then reads "change
over dtau, in column-scale units"), momentum rows divided by f0 * 1 cm/s and continuity rows
by H * 1 cm/s / L (L the square root of the mean cell area, H = 4000 m). The preconditioner
"none" is the identity in these variables.

    problem = SteadyProblem(model, ...)
    x, history = march(problem, problem.state_fields(), precond="column", dt_first=...)
"""

import time

import numpy as np

from .krylov import gmres
from .precondition import Block, ExactMomentum, MomentumBlock, TracerColumns

YEAR = 360 * 86400.0
COLUMN_SCALE = {"temp": 1.0, "salt": 0.1, "u": 0.01, "v": 0.01, "ps": 1.0}
TRACERS = ("temp", "salt")


class Scaling:
    """Column scales c and row weights w of the unknowns (see module docstring)."""

    def __init__(self, problem, dtau, f0=1e-4, depth=4000.0, dtau_local=None):
        vs = problem.vs
        area = np.asarray(vs.area_t)[2:-2, 2:-2][problem.mask["ps"]]
        L = float(np.sqrt(area.mean()))
        self.c = {k: COLUMN_SCALE[k] for k in problem.unknowns}
        self.w = {}
        for k in problem.unknowns:
            if k in TRACERS:
                self.w[k] = (dtau if dtau_local is None else dtau_local[k]) / COLUMN_SCALE[k]
            elif k in ("u", "v"):
                self.w[k] = 1.0 / (f0 * COLUMN_SCALE["u"])
            else:
                self.w[k] = L / (depth * COLUMN_SCALE["u"])


class Packer:
    """Flat numpy vectors of the wet entries of the unknowns <-> dicts of fields."""

    def __init__(self, problem):
        self.keys = problem.unknowns
        self.mask = {k: problem.mask[k] for k in self.keys}
        self.sizes = [int(self.mask[k].sum()) for k in self.keys]

    def pack(self, fields, weights=None):
        parts = []
        for k in self.keys:
            a = np.asarray(fields[k])[self.mask[k]]
            parts.append(a * self._w(weights, k) if weights is not None else a)
        return np.concatenate(parts)

    def _w(self, weights, k):
        """A scalar weight, or a field of weights (local dtau) at the wet entries."""
        w = weights[k]
        return np.asarray(w)[self.mask[k]] if np.ndim(w) else w

    def unpack(self, vec, weights=None):
        out, i = {}, 0
        for k, n in zip(self.keys, self.sizes):
            a = np.zeros(self.mask[k].shape)
            a[self.mask[k]] = vec[i : i + n] * (self._w(weights, k) if weights is not None else 1.0)
            out[k] = a
            i += n
        return out


def residual_norms(problem, F):
    """RMS of each block of F over its wet points: degC/yr, (g/kg)/yr, m/s^2, m/s."""
    out = {}
    for k in problem.unknowns:
        a = np.asarray(F[k])[problem.mask[k]]
        out[k] = float(np.sqrt(np.mean(a**2))) * (YEAR if k in TRACERS else 1.0)
    return out


def solve_step(
    problem, x, dtau, precond="none", rtol=1e-3, restart=100, max_iter=300, log=None, F=None, coarse=None, patches=None,
    momentum=None, dtau_local=None,
):  # fmt: skip
    """
    One linear solve (P/dtau - J) dx = F(x) at x by GMRES. Returns (dx dict, info dict).

    dtau_local: optional local pseudo-time step, a dict of fields (seconds) for "temp" and
    "salt": P/dtau becomes 1/dtau_local on those rows (pseudo-transient continuation with
    local time steps; the fixed points dx = 0 <=> F = 0 are unchanged). Only with precond
    "none" or a function (the built-in preconditioners assume one dtau).

    precond: "none"; a "+"-separated combination of "column" (TracerColumns on T, S) and
    "momentum" (MomentumBlock on u, v, ps) or "exact" (ExactMomentum: sparse LU of the
    momentum rows without momentum advection), block-diagonal, or block Gauss-Seidel in that
    order with "+gs" (e.g. "column+momentum+gs": the momentum part sees the residual minus
    the effect of the tracer correction; one extra product by J per GMRES iteration);
    unknowns no piece covers get the identity in the scaled variables. Adding "coarse" makes
    it the smoother of a two-level preconditioner (coarse.py; "post" smooths again after the
    coarse correction; "coarseT" instead gives only T and S a coarse level; "coarseS" gives T
    and S a coarse level on which the velocities and p_s are slaved to them through the
    momentum piece, coarse.py); `coarse` (a coarse.CoarseOperator at this x) is built if not
    given. "patch" replaces the column and momentum pieces as the smoother by the overlapping
    patch solves of patches.py (tracers and velocities together); `patches` (a
    patches.PatchSmoother at this x) is built if not given. "exact" with "patch" and
    "coarseS" builds ExactMomentum only for the coarse level. "schur" (with "exact" or
    "momentum", optionally "coarseS") is the block factorisation of patches.py: momentum solved
    globally, tracers by patch solves of the tracer Schur complement and the slaved coarse
    level; `patches` is then the tracer PatchSmoother on the slaved-velocity operator.
    `momentum` (an ExactMomentum or MomentumBlock at this x) replaces building one.
    Or a function
    (problem, x, dtau, scaling) -> M^-1 (dict of residual fields -> dict of corrections,
    unscaled).
    """
    if dtau_local is not None and not (precond == "none" or callable(precond)):
        raise NotImplementedError("dtau_local needs precond 'none' or a function")
    pk = Packer(problem)
    sc = Scaling(problem, dtau, dtau_local=dtau_local)
    dt = {k: (dtau if dtau_local is None else np.asarray(dtau_local[k])) for k in TRACERS}
    F_lin, Jx = problem.linearize(x)
    if F is None:
        F = F_lin
    b = pk.pack(F, sc.w)

    def apply_A_fields(dx):
        J = Jx(dx)
        return {k: (np.asarray(dx[k]) / dt[k] if k in TRACERS else 0.0) - np.asarray(J[k]) for k in pk.keys}

    def apply_A(y):
        return pk.pack(apply_A_fields(pk.unpack(y, sc.c)), sc.w)

    t_pre = time.time()
    if precond == "none":
        Minv_s = None
    else:
        if callable(precond):
            M = precond(problem, x, dtau, sc)
        else:
            parts = precond.split("+")
            unknown = set(parts) - {"column", "momentum", "exact", "gs", "coarse", "coarseT", "coarseS", "post", "patch", "schur"}
            if unknown:
                raise ValueError(f"unknown preconditioner parts {unknown}")
            coeffs = problem.coefficients(x)
            pieces = []
            if "column" in parts and any(k in problem.unknowns for k in TRACERS):
                pieces.append(TracerColumns(problem, x, dtau, coeffs))
            only_coarse = "patch" in parts and coarse is not None  # momentum pieces needed only for the coarse level
            if momentum is not None and ("momentum" in parts or "exact" in parts):
                if not only_coarse:
                    pieces.append(momentum)
            else:
                if "momentum" in parts and "u" in problem.unknowns and not only_coarse:
                    pieces.append(MomentumBlock(problem, x, coeffs))
                if "exact" in parts and "u" in problem.unknowns and not only_coarse:
                    pieces.append(ExactMomentum(problem, x, coeffs, log=log))
            identity = {k: sc.c[k] * sc.w[k] for k in pk.keys}
            M = Block(pieces, identity, apply_A_fields if "gs" in parts else None)
        inv_w = {k: 1.0 / v for k, v in sc.w.items()}
        inv_c = {k: 1.0 / v for k, v in sc.c.items()}

        def Minv_s(r):
            return pk.pack(M(pk.unpack(r, inv_w)), inv_c)

        if not callable(precond) and "patch" in parts:
            from .patches import PatchSmoother

            if patches is None:
                patches = PatchSmoother(problem, x, Jx=Jx, log=log)
            Minv_s = patches.factor(dtau, log=log)

        if not callable(precond) and "schur" in parts:
            from .coarse import Aggregation, CoarseOperator, make_slave
            from .patches import PatchSmoother, SchurFactorisation

            mom = momentum or next(p for p in pieces if isinstance(p, (ExactMomentum, MomentumBlock)))
            is_tr = np.concatenate([np.full(n, k in TRACERS) for k, n in zip(pk.keys, pk.sizes)])
            mfields = tuple(mom.fields)

            def momentum_s(r):
                f = pk.unpack(r, inv_w)
                corr = mom({k: f[k] for k in mfields})
                full = {k: (np.asarray(corr[k]) if k in corr else np.zeros(pk.mask[k].shape)) for k in pk.keys}
                return np.where(is_tr, 0.0, pk.pack(full, inv_c))

            if patches is None:
                sc1 = Scaling(problem, 1.0)

                def Jt(y):
                    return pk.pack(Jx(pk.unpack(y, sc1.c)), sc1.w)

                slave = make_slave(problem, Jt, mom)
                patches = PatchSmoother(problem, x, Jx=Jx, log=log, fields=TRACERS, op=lambda y: Jt(y + slave(y)))
            if "coarseS" in parts and coarse is None:
                coarse = CoarseOperator(problem, x, agg=Aggregation(problem, fields=TRACERS), Jx=Jx, log=log, momentum=mom)
            Minv_s = SchurFactorisation(
                apply_A, momentum_s, is_tr, patches.factor(dtau, log=log), coarse if "coarseS" in parts else None, dtau
            )

        elif not callable(precond) and ("coarse" in parts or "coarseT" in parts or "coarseS" in parts):
            from .coarse import Aggregation, CoarseOperator, TwoLevel

            if coarse is None:
                agg = Aggregation(problem, fields=TRACERS if ("coarseT" in parts or "coarseS" in parts) else None)
                mom = None
                if "coarseS" in parts:
                    mom = momentum or next(p for p in pieces if isinstance(p, (ExactMomentum, MomentumBlock)))
                coarse = CoarseOperator(problem, x, agg=agg, Jx=Jx, log=log, momentum=mom)
            smoother = Minv_s if (pieces or "patch" in parts) else None
            Minv_s = TwoLevel(coarse, dtau, smoother, apply_A, post="post" in parts)

    t_pre = time.time() - t_pre
    t0 = time.time()
    y, rel, its, hist = gmres(apply_A, b, Minv_s, rtol=rtol, restart=restart, max_iter=max_iter, log=log)
    dx = pk.unpack(y, sc.c)
    return dx, {"iterations": its, "rel_residual": rel, "history": hist, "wall": time.time() - t0, "setup": t_pre}


def step_too_big(problem, dx, max_change=3.0, max_change_salt=0.5, max_change_convecting=20.0):
    """Is the step dx too big (see the module docstring)? Returns (too_big, max|dT|, max|dS|)."""
    mT = problem.mask["temp"]
    change = float(np.abs(dx["temp"][mT]).max()) if "temp" in dx else 0.0
    change_s = float(np.abs(dx["salt"][mT]).max()) if "salt" in dx else 0.0
    too_big = not np.isfinite(change) or not np.isfinite(change_s) or change > max_change or change_s > max_change_salt
    if too_big and np.isfinite(change) and change_s <= max_change_salt and max_change_convecting is not None and problem.convecting is not None:
        near = np.zeros(mT.shape, dtype=bool)
        near |= problem.convecting
        near[..., 1:] |= problem.convecting[..., :-1]
        quiet = float(np.abs(dx["temp"][mT & ~near]).max()) if (mT & ~near).any() else 0.0
        too_big = quiet > max_change or change > max_change_convecting
    return too_big, change, change_s


def march(
    problem, x, precond="none", dt_first=86400.0, growth=2.0, max_change=3.0, max_change_convecting=20.0,
    max_change_salt=0.5, max_steps=30, max_elapsed=None, tol=None, convection=True, rtol=1e-3, restart=100,
    max_iter=300, log=print, gmres_log=None, callback=None,
):  # fmt: skip
    """
    Pseudo-time march from x (dict of all five fields; only problem.unknowns change).
    dt_first and max_elapsed in seconds. Stops after max_steps linear solves, once the
    elapsed pseudo-time reaches max_elapsed, or when the rms temperature tendency falls
    below tol (degC/yr). callback(x, record), if given, is called after each accepted step.
    Returns (x, history): history[i] is a dict per linear solve.
    """
    x = {k: np.asarray(v).copy() for k, v in x.items()}

    def evaluate(x):
        n_conv = problem.update_convection(x) if convection else 0
        F = problem.residual(x)
        return F, residual_norms(problem, F), n_conv

    F, norms, n_conv = evaluate(x)
    elapsed, dtau = 0.0, dt_first
    history = [{"elapsed": 0.0, "dtau": 0.0, "norms": norms, "convecting": n_conv, "accepted": True}]
    log(f"   start: convecting {n_conv}, " + ", ".join(f"rms F_{k} {v:.3e}" for k, v in norms.items()))
    for _ in range(max_steps):
        dx, info = solve_step(problem, x, dtau, precond, rtol, restart, max_iter, gmres_log, F=F)
        too_big, change, change_s = step_too_big(problem, dx, max_change, max_change_salt, max_change_convecting)
        rec = {"dtau": dtau, "gmres": info["iterations"], "rel": info["rel_residual"], "wall": info["wall"],
               "max_dT": change, "max_dS": change_s}  # fmt: skip
        if too_big:
            rec.update(accepted=False, elapsed=elapsed)
            history.append(rec)
            log(f"   dtau {dtau / YEAR:10.4f} yr: rejected, max|dT| {change:.2f}, max|dS| {change_s:.2f}; "
                f"GMRES {info['iterations']} its, rel {info['rel_residual']:.1e}, {info['wall']:.0f} s")  # fmt: skip
            dtau *= 0.5
            continue
        for k, v in dx.items():
            x[k] = x[k] + v
        elapsed += dtau
        F, norms, n_conv = evaluate(x)
        rec.update(accepted=True, elapsed=elapsed, norms=norms, convecting=n_conv)
        history.append(rec)
        log(f"   dtau {dtau / YEAR:10.4f} yr: GMRES {info['iterations']:4d} its, rel {info['rel_residual']:.1e}, "
            f"{info['wall']:6.1f} s; max|dT| {change:5.2f}; convecting {n_conv}; "
            + ", ".join(f"F_{k} {v:.2e}" for k, v in norms.items()))  # fmt: skip
        if callback is not None:
            callback(x, rec)
        if tol is not None and norms.get("temp", np.inf) < tol:
            break
        if max_elapsed is not None and elapsed >= max_elapsed:
            break
        dtau = dtau * growth
    return x, history
