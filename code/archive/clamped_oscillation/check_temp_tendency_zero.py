#!/usr/bin/env python3
"""
Confirm that temperature is exactly unchanged, step to step, in the clamped-to-the-
wrong-linear-solve-estimate experiment -- i.e. that clamping genuinely holds temperature
fixed (zero net tendency after the initial substitution), rather than merely approximately
so.

Run in the `veros` conda environment:
    python check_temp_tendency_zero.py
"""
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
FRESH_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_fresh.restart.h5")
LINSOLVE_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_linsolve.restart.h5")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)


def read_full(restart_file, name):
    with h5py.File(restart_file, "r") as f:
        return np.array(f[f"core/{name}"])


def make_clamper(frozen_values):
    from veros import veros_routine
    from veros.core.operators import at, update
    from veros.core.operators import numpy as npx

    names = list(frozen_values.keys())

    @veros_routine
    def _clamp(state):
        vs = state.variables
        for name in names:
            current = getattr(vs, name)
            setattr(vs, name, update(current, at[...], npx.asarray(frozen_values[name])))

    def clamp(state):
        _clamp(state)

    return clamp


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
    N_DAYS = 6
    model = setup_model("check_temp_tendency_zero", FRESH_RESTART_FILE, N_DAYS)
    state = model.state

    frozen_temp = read_full(LINSOLVE_RESTART_FILE, "temp")
    clamp = make_clamper({"temp": frozen_temp})
    clamp(state)

    tau = int(state.variables.tau)
    temp_clamped = np.array(state.variables.temp[..., tau]).copy()
    print(f"After initial clamp: max|temp - T_solved| = {np.max(np.abs(temp_clamped - frozen_temp[..., tau])):.3e}")

    for day in range(1, N_DAYS + 1):
        tau_before = int(state.variables.tau)
        temp_before = np.array(state.variables.temp[..., tau_before]).copy()

        model.step(state)

        tau_internal = int(state.variables.tau)  # tau has rotated; this is the just-written taup1 (pre-clamp)
        temp_internal = np.array(state.variables.temp[..., tau_internal]).copy()
        internal_tendency = np.max(np.abs(temp_internal - temp_before)) / 86400.0

        clamp(state)
        temp_after_clamp = np.array(state.variables.temp[..., tau_internal]).copy()
        net_change = np.max(np.abs(temp_after_clamp - temp_before))

        print(
            f"day {day}: Veros's own internal update would have changed temp by up to "
            f"{np.max(np.abs(temp_internal - temp_before)):.6e} degC "
            f"(internal tendency ~{internal_tendency:.3e} degC/s); "
            f"after re-clamping, net change from the start of the day = {net_change:.3e} degC"
        )


if __name__ == "__main__":
    main()
