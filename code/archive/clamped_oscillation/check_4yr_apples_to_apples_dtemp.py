#!/usr/bin/env python3
"""
Same one-step, same-circulation comparison as check_4yr_apples_to_apples.py, but using
the dtemp-patched restart (warmup_0004yr_linsolve_dtemp.restart.h5), to see whether fixing
the stale Adams-Bashforth tendency removes (or reduces) the shock seen with only
core/temp patched.

Run in the `veros` conda environment:
    python check_4yr_apples_to_apples_dtemp.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
INIT_STATE_FILE = os.path.join(CONFIG_DIR, "Init_state.restart.h5")
PATCHED_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_linsolve_dtemp.restart.h5")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)
from build_advection_matrix import COST, SHAPE  # noqa: E402
from build_vertical_mixing_matrix import temperature_from_restart  # noqa: E402


def l2_norm(x, weight=None):
    if weight is None:
        return float(np.sqrt(np.sum(x**2)))
    return float(np.sqrt(np.sum(weight * x**2)))


def interior(a):
    return np.asarray(a)[2:-2, 2:-2, ...]


def setup_model(identifier, restart_file, runlen_days):
    from global_4deg_no_cycle import GlobalFourDegreeSetup

    os.chdir(CONFIG_DIR)
    for suffix in ("averages.nc", "snapshot.nc"):
        leftover = os.path.join(CONFIG_DIR, f"{identifier}.{suffix}")
        if os.path.exists(leftover):
            os.remove(leftover)
    model = GlobalFourDegreeSetup(
        identifier,
        runlen_days * 86400.0,
        os.path.relpath(restart_file, CONFIG_DIR),
        snap_out_freq=86400 * 30,
        restart_mode=True,
    )
    model.setup()
    os.chdir(HERE)
    return model


def main():
    weight3 = np.broadcast_to(COST[np.newaxis, :, np.newaxis], SHAPE)
    T_0 = temperature_from_restart(INIT_STATE_FILE).reshape(SHAPE)
    norm_T0_unw = l2_norm(T_0)
    norm_T0_w = l2_norm(T_0, weight3)

    model = setup_model("linsolve_4yr_dtemp_step", PATCHED_RESTART_FILE, 1)
    state = model.state
    tau = int(state.variables.tau)
    T_star = interior(state.variables.temp[..., tau]).copy()
    model.step(state)
    tau_after = int(state.variables.tau)
    T_phi = interior(state.variables.temp[..., tau_after]).copy()
    diff = T_phi - T_star
    score_unw = l2_norm(diff) / (l2_norm(T_star) + norm_T0_unw)
    score_w = l2_norm(diff, weight3) / (l2_norm(T_star, weight3) + norm_T0_w)

    print("\n=== One-step score, linear-solve temperature WITH dtemp patched ===")
    print(f"unweighted = {score_unw:.6e}")
    print(f"weighted   = {score_w:.6e}")
    print("\n(compare: own temperature = 2.378342e-05 unweighted, 2.154773e-05 weighted;")
    print(" linear-solve WITHOUT dtemp patch = 5.026989e-05 unweighted, 4.552189e-05 weighted)")


if __name__ == "__main__":
    main()
