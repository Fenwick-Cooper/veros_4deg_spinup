#!/usr/bin/env python3
"""
The competition entry's spin-up (code/competition/competition_spin-up.py: rounds of 10 Veros
days and a coupled pseudo-time solve of 30, 60, 60 and 2000 pseudo-years, then Veros until
the temperature score first falls below 1e-5) with each linear solve done matrix-free
(coupled_step.py) instead of by sparse LU. Everything else is the entry's code
(spinup/spinup_from_init.py).

Reports the RMS distance (wet cells, unweighted) of the temperature from T_2000 (year 2000
of the reference run) after each round and at the crossing, from the states saved by
--save-states, and the solver statistics of every step.

--linear-solver lu runs the same pipeline with the entry's LU solve, in the same
environment (matrix_free.residual is imported first either way: it switches off Veros's
special TDMA and patches the derivative of sqrt, which changes Veros's values at round-off
level only), for an exact comparison.

    python code/matrix_free/spinup_matrix_free.py [--linear-solver matrix-free|lu] [--check-lu]
           [--cycles 10:30y:0.125,...] [--precond schur+exact+coarseS] [--rtol 1e-6] [--rebuild-every 1] [--tag NAME]

Writes data/intermediate/from_init/cycles_<tag>.csv, cycles_<tag>_states.npz (spinup_from_init)
and data/intermediate/matrix_free/spinup_<tag>.json (step statistics and distances).
"""

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # code/
import paths  # noqa: E402  (puts the subdirectories of code/ on the Python path)
import matrix_free.residual  # noqa: E402,F401  (before Veros: differentiable settings)

import numpy as np  # noqa: E402

import spinup_from_init  # noqa: E402  (imports Veros, after matrix_free.residual)
from build_advection_matrix import SHAPE, get_mask_t  # noqa: E402
from build_vertical_mixing_matrix import temperature_from_restart  # noqa: E402

ENTRY_CYCLES = "10:30y:0.125,10:60y:2,10:60y:4,10:2000y:32"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--linear-solver", default="matrix-free", choices=["matrix-free", "lu"])
    ap.add_argument("--cycles", default=ENTRY_CYCLES)
    ap.add_argument("--precond", default="schur+exact+coarseS")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--rebuild-every", type=int, default=1, help="rebuild the preconditioner every N new states (0: once per round)")
    ap.add_argument("--refresh", nargs="*", default=[], choices=["momentum", "patches", "coarse"],
                    help="pieces rebuilt at every new state even when the rest is kept (--rebuild-every)")
    ap.add_argument("--check-lu", action="store_true", help="also solve every step by LU and log the difference")
    ap.add_argument("--post-days", type=int, default=3600)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or ("mf" if args.linear_solver == "matrix-free" else "lu")

    steps = []
    if args.linear_solver == "matrix-free":
        from matrix_free.coupled_step import MatrixFreeStep

        def factory(restart_file):
            step = MatrixFreeStep(restart_file, precond=args.precond, rtol=args.rtol, max_iter=args.max_iter,
                                  check_lu=args.check_lu, rebuild_every=args.rebuild_every, refresh=args.refresh, log=lambda s: print(f"[cycles_{tag}]   {s.strip()}", flush=True))  # fmt: skip
            steps.append(step)
            return step

        spinup_from_init.LINEAR_SOLVE_FACTORY = factory

    t0 = time.time()
    result = spinup_from_init.main(
        ["--cycles", args.cycles, "--closures", "energies", "--post-days", str(args.post_days), "--confirm", "1", "--save-states",
         "--tag", tag]
    )  # fmt: skip
    wall = time.time() - t0

    mask = get_mask_t() > 0
    T2000 = temperature_from_restart(paths.T2000_FILE).reshape(SHAPE)
    states = np.load(os.path.join(spinup_from_init.OUT_DIR, f"cycles_{tag}_states.npz"))
    dist = {}
    for k in states.files:
        d = np.where(mask, states[k].astype(float) - T2000, 0.0)
        dist[k] = float(np.sqrt((d**2).sum() / mask.sum()))
        print(f"rms(T - T_2000) {k:>22}: {dist[k]:.4f} degC", flush=True)
    out = {
        "linear_solver": args.linear_solver, "cycles": args.cycles, "precond": args.precond, "rtol": args.rtol,
        "max_iter": args.max_iter, "rebuild_every": args.rebuild_every, "refresh": args.refresh, "wall_s": round(wall), "first": result["first"], "rms_T2000": dist,
        "rounds": [s.records for s in steps],
    }  # fmt: skip
    path = os.path.join(paths.INTERMEDIATE_DIR, "matrix_free", f"spinup_{tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"total wall time {wall:.0f} s; results in {path}", flush=True)
    for f in pathlib.Path(".").glob("mf_coupled_step.*.nc"):
        f.unlink()


if __name__ == "__main__":
    main()
