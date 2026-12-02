#!/usr/bin/env python3
"""
Day-to-day score_u, score_v at the real end of the 200-year spin-up
(spinup_200_72000.restart.h5), using the same score construction as everywhere else in
this directory (X_0 fixed as Init_state.restart.h5's own u, v), for comparison against
the oscillation amplitude seen when temperature is clamped to the (wrong) linear-solve
estimate.

Run in the `veros` conda environment:
    python check_spinup200_uv_oscillation.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
INIT_STATE_FILE = os.path.join(CONFIG_DIR, "Init_state.restart.h5")
SPINUP200_FILE = os.path.join(CONFIG_DIR, "spinup_200_72000.restart.h5")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)


def read_interior_tau(restart_file, name):
    import h5py

    with h5py.File(restart_file, "r") as f:
        tau = int(f["core/tau"][()])
        arr = f[f"core/{name}"]
        if arr.ndim == 4:
            return np.array(arr[2:-2, 2:-2, :, tau])
        return np.array(arr[2:-2, 2:-2, tau])


def interior(a):
    a = np.asarray(a)
    if a.ndim == 3:
        return a[2:-2, 2:-2, :]
    return a[2:-2, 2:-2]


def l2_norm(x):
    return float(np.sqrt(np.sum(np.asarray(x) ** 2)))


def setup_model(identifier, restart_file, n_days):
    from global_4deg_no_cycle import GlobalFourDegreeSetup

    os.chdir(CONFIG_DIR)
    for suffix in ("averages.nc", "snapshot.nc"):
        leftover = os.path.join(CONFIG_DIR, f"{identifier}.{suffix}")
        if os.path.exists(leftover):
            os.remove(leftover)
    model = GlobalFourDegreeSetup(
        identifier,
        n_days * 86400.0,
        os.path.relpath(restart_file, CONFIG_DIR),
        snap_out_freq=86400 * 30,
        restart_mode=True,
    )
    model.setup()
    os.chdir(HERE)
    return model


def main():
    N_DAYS = 12
    FREE_NAMES = ["u", "v"]

    model = setup_model("spinup200_uv_check", SPINUP200_FILE, N_DAYS)
    state = model.state

    X0 = {name: read_interior_tau(INIT_STATE_FILE, name) for name in FREE_NAMES}
    norm_X0 = {name: l2_norm(X0[name]) for name in FREE_NAMES}
    print("norm(X_0):", {k: f"{v:.6e}" for k, v in norm_X0.items()})

    X_star = {}
    for name in FREE_NAMES:
        tau = int(state.variables.tau)
        X_star[name] = interior(getattr(state.variables, name)[..., tau]).copy()
        print(f"norm({name}*) at day 0 = {l2_norm(X_star[name]):.6e}")

    for day in range(1, N_DAYS + 1):
        model.step(state)
        tau_after = int(state.variables.tau)
        line = f"day {day:3d} "
        for name in FREE_NAMES:
            X_phi = interior(getattr(state.variables, name)[..., tau_after]).copy()
            diff = X_phi - X_star[name]
            score = l2_norm(diff) / (l2_norm(X_star[name]) + norm_X0[name])
            line += f" score_{name}={score:.6e}"
            X_star[name] = X_phi
        print(line)


if __name__ == "__main__":
    main()
