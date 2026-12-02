#!/usr/bin/env python3
"""
How far is each preconditioner M from the exact inverse of the coupled pseudo-time-step
operator A = P/dtau - J, block by block? (The competition's 4-degree model, coupled problem
T, u, v, p_s, as in count_iterations.py.)

A good preconditioner makes M^-1 A close to the identity. This script measures the error
E = M^-1 A - I directly, without GMRES:

  1. Block table. For each unknown j (temp, u, v, ps) a random vector v nonzero only on j
     (scaled variables, RMS 1) is put through E; the table entry (i, j) is RMS of (E v) on
     unknown i. Diagonal entries: how well each piece inverts its own block. Off-diagonal
     entries: coupling the preconditioner leaves out (or gets wrong). For an exact M every
     entry is 0; entries of order 1 or more mean GMRES must resolve that coupling itself.
  2. Spectrum. 40 Arnoldi steps on M^-1 A give Ritz values (approximate eigenvalues). GMRES
     converges fast when they cluster near 1, away from 0; real parts near or below 0, or a
     wide spread, mean slow or stalled convergence. For the smallest Ritz values the share of
     the eigenvector on each unknown is printed: p_s has a null space (checkerboard / per
     basin), so A itself has zero eigenvalues with eigenvectors on p_s; those are harmless
     (the right-hand side has no component there), unlike small eigenvalues on temp, u, v.

A is also tabulated (RMS of A v on block i, v on block j) to show how strong each coupling is
in the scaled variables GMRES works in.

usage: python code/matrix_free/probe_preconditioner.py [--dtau-days 1 45 360]
           [--precond column column+exact column+exact+gs schur+exact]
"""

import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # code/
import paths  # noqa: E402,F401  (puts the subdirectories of code/ on the Python path)
import matrix_free.residual as mf  # noqa: E402  (before Veros: differentiable settings)
import global_4deg_no_cycle  # noqa: E402,F401  (the competition setup; selects JAX)

import numpy as np  # noqa: E402

import matrix_free.march as march  # noqa: E402
from count_iterations import DEFAULT, IDENTIFIER, steady_circulation  # noqa: E402
from veros_model import setup_model  # noqa: E402

UNKNOWNS = ("temp", "u", "v", "ps")


class _Captured(Exception):
    pass


def capture(problem, x, dtau, precond, **kw):
    """apply_A and Minv_s (scaled variables) that solve_step would hand to GMRES."""
    got = {}

    def fake_gmres(apply_A, b, Minv_s, **_):
        got.update(apply_A=apply_A, Minv=Minv_s if Minv_s is not None else (lambda r: r))
        raise _Captured

    real = march.gmres
    march.gmres = fake_gmres
    try:
        march.solve_step(problem, x, dtau, precond=precond, **kw)
    except _Captured:
        pass
    finally:
        march.gmres = real
    return got["apply_A"], got["Minv"]


def block_table(op, sizes, rng, n_rep=2):
    """RMS of op(v) on block i for random v (RMS 1) on block j, averaged over n_rep vectors."""
    edges = np.cumsum([0] + sizes)
    T = np.zeros((len(sizes), len(sizes)))
    for j in range(len(sizes)):
        for _ in range(n_rep):
            v = np.zeros(edges[-1])
            v[edges[j] : edges[j + 1]] = rng.standard_normal(sizes[j])
            y = op(v)
            for i in range(len(sizes)):
                T[i, j] += np.sqrt(np.mean(y[edges[i] : edges[i + 1]] ** 2)) / n_rep
    return T


def ritz(op, n, m, rng):
    """Ritz values and vectors of op from m Arnoldi steps."""
    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    v = rng.standard_normal(n)
    V[:, 0] = v / np.linalg.norm(v)
    for k in range(m):
        w = op(V[:, k])
        for i in range(k + 1):
            H[i, k] = V[:, i] @ w
            w -= H[i, k] * V[:, i]
        H[k + 1, k] = np.linalg.norm(w)
        if H[k + 1, k] < 1e-12:
            m = k + 1
            break
        V[:, k + 1] = w / H[k + 1, k]
    lam, Y = np.linalg.eig(H[:m, :m])
    return lam, V[:, :m] @ Y


def show(title, T):
    print(f"   {title}  (row: block of the result; column: block of the input)")
    print("            " + "".join(f"{k:>10}" for k in UNKNOWNS))
    for i, k in enumerate(UNKNOWNS):
        print(f"   {k:>8} " + "".join(f"{T[i, j]:10.1e}" for j in range(len(UNKNOWNS))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restart", default=DEFAULT)
    ap.add_argument("--dtau-days", nargs="+", type=float, default=[1, 45, 360])
    ap.add_argument("--precond", nargs="+", default=["column", "column+exact", "column+exact+gs", "schur+exact"])
    ap.add_argument("--exact-mode", default="ilu-dense-schur")
    ap.add_argument("--arnoldi", type=int, default=40)
    args = ap.parse_args()
    from matrix_free.precondition import ExactMomentum

    ExactMomentum.mode = args.exact_mode

    model = setup_model(IDENTIFIER, args.restart, 1)
    for d in model.state.diagnostics.values():
        d.sampling_frequency = d.output_frequency = 0.0
    problem = mf.SteadyProblem(
        model, form="unsplit", closures="energies", freeze=("slopes", "closures"), nonlinear_momentum=False, unknowns=UNKNOWNS,
    )  # fmt: skip
    x = {k: np.asarray(v) for k, v in problem.state_fields().items()}
    x["u"], x["v"], x["ps"] = steady_circulation(args.restart, x["temp"])
    problem.update_convection(x)
    pk = march.Packer(problem)
    sizes, n = pk.sizes, sum(pk.sizes)
    print(f"--- coupled problem, {n} unknowns: " + ", ".join(f"{k} {s}" for k, s in zip(pk.keys, sizes)), flush=True)

    t0 = time.time()
    mom = ExactMomentum(problem, x, problem.coefficients(x), log=print)
    print(f"   exact momentum ({args.exact_mode}) set up in {time.time() - t0:.0f} s", flush=True)
    patches = None
    if any("schur" in pc.split("+") for pc in args.precond):
        from matrix_free.coarse import make_slave
        from matrix_free.patches import PatchSmoother

        sc1 = march.Scaling(problem, 1.0)
        _, Jx = problem.linearize(x)

        def Jt(y):
            return pk.pack(Jx(pk.unpack(y, sc1.c)), sc1.w)

        slave = make_slave(problem, Jt, mom)
        patches = PatchSmoother(problem, x, Jx=Jx, log=print, fields=("temp",), op=lambda y: Jt(y + slave(y)), dtype=np.float64)
        print(f"   check: tracer Schur patch matrices vs the slaved operator: {patches.check():.1e}", flush=True)

    for days in args.dtau_days:
        dtau = days * 86400.0
        print(f"\n=== dtau {days:g} d", flush=True)
        rng = np.random.default_rng(1)
        apply_A, _ = capture(problem, x, dtau, "none")
        show("A (scaled)", block_table(apply_A, sizes, rng))
        for pc in args.precond:
            t0 = time.time()
            apply_A, Minv = capture(problem, x, dtau, pc, momentum=mom if "exact" in pc.split("+") else None, patches=patches)

            def E(v):
                return Minv(apply_A(v)) - v

            rng = np.random.default_rng(1)
            T = block_table(E, sizes, rng)
            lam, X = ritz(lambda v: Minv(apply_A(v)), n, args.arnoldi, rng)
            print(f"\n   [{pc}]  ({time.time() - t0:.0f} s)")
            show("E = M^-1 A - I", T)
            print(f"   Ritz values of M^-1 A ({len(lam)}): Re in [{lam.real.min():.2g}, {lam.real.max():.2g}], "
                  f"|lambda| in [{np.abs(lam).min():.2g}, {np.abs(lam).max():.2g}], "
                  f"{int((lam.real < 0.1).sum())} with Re < 0.1", flush=True)  # fmt: skip
            edges = np.cumsum([0] + sizes)
            for i in np.argsort(np.abs(lam))[:4]:  # the smallest: where does the eigenvector live?
                w = np.abs(X[:, i]) ** 2
                share = [w[edges[b] : edges[b + 1]].sum() / w.sum() for b in range(len(sizes))]
                print(f"      lambda {lam[i].real:+.3g}{lam[i].imag:+.2g}i, eigenvector share "
                      + ", ".join(f"{k} {f:.2f}" for k, f in zip(UNKNOWNS, share)))
    for f in __import__("glob").glob(f"{IDENTIFIER}.*.nc"):
        os.remove(f)


if __name__ == "__main__":
    main()
