#!/usr/bin/env python3
"""
Compute the normalised one-step score

    score = norm( phi(T*) - T* ) / ( norm(T*) + norm(T_0) )

where norm() is the L2 norm, T_0 is the temperature field of Init_state.restart.h5
(fixed, the same for every case below), T* is the temperature put into Veros before the
step, and phi(T*) is the temperature Veros returns one time step later (from the same
restart's own velocities, salinity, etc.; only the initial temperature is varied).

Four cases, matching the earlier RMS comparisons:
  1. spinup_min_0090.restart.h5, its own temperature
  2. spinup_200_72000.restart.h5, its own temperature
  3. spinup_200_72000.restart.h5, temperature replaced by steady_state_temperature.nc
  4. spinup_min_0090.restart.h5, temperature replaced by linear_solve_temperature_spinup_min_0090.nc

Latitude weighting: since this is a lat-lon grid, a grid cell's physical area is
proportional to cos(latitude), not uniform -- an unweighted sum of squared grid-point
values over-counts high latitudes relative to the tropics (polar cells cover far less
physical area per grid point). Both the unweighted score (norm = sqrt(sum x^2)) and the
latitude-weighted score (norm = sqrt(sum cos(phi_j) x^2), weighting every column at row j
by cos(phi_j), independent of i and k) are computed for all four cases; any overall
normalisation of the weights cancels in the ratio, so using raw cos(phi_j) (rather than,
say, weights that sum to 1) does not change the score.

Run in the `veros` conda environment:

    python compute_normalized_score.py
"""

import os
import shutil
import sys
import tempfile

import h5netcdf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
INIT_STATE_FILE = os.path.join(CONFIG_DIR, "Init_state.restart.h5")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)
from build_advection_matrix import COST, SHAPE, get_mask_t  # noqa: E402
from build_vertical_mixing_matrix import temperature_from_restart  # noqa: E402


def veros_model(restart_file):
    from global_4deg_no_cycle import GlobalFourDegreeSetup

    workdir = tempfile.mkdtemp(prefix="veros_score_")
    for name in ("forcing_4deg_global_annual_mean.nc", "ecmwf_4deg_monthly_nc4.nc"):
        os.symlink(os.path.join(CONFIG_DIR, name), os.path.join(workdir, name))
    os.symlink(restart_file, os.path.join(workdir, "restart.h5"))
    os.chdir(workdir)

    model = GlobalFourDegreeSetup("score", 86400.0, "./restart.h5", restart_mode=True)
    model.setup()
    return model, workdir


def interior(a):
    return np.asarray(a)[2:-2, 2:-2, ...]


def set_temp_level(state, level, field):
    """Set temp[2:-2, 2:-2, :, level] = field (90, 40, 15), keeping the x-halos periodic."""
    from veros import veros_routine
    from veros.core import utilities
    from veros.core.operators import at, update
    from veros.core.operators import numpy as npx

    @veros_routine
    def run(state):
        vs = state.variables
        t = update(vs.temp[..., level], at[2:-2, 2:-2, :], npx.asarray(field))
        vs.temp = update(vs.temp, at[..., level], utilities.enforce_boundaries(t, True))

    run(state)


def load_temperature_field(path):
    with h5netcdf.File(path, "r") as f:
        T = np.array(f.variables["temp"])
    return np.where(np.isnan(T), 0.0, T)  # land cells (NaN in the file) -> 0, as in the restart


def step_temperature(restart_file, initial_temp=None):
    """(T_star, phi(T_star)), both (90, 40, 15), from one real Veros step on restart_file,
    optionally with the initial (tau) temperature replaced by initial_temp."""
    model, workdir = veros_model(restart_file)
    state = model.state
    try:
        vs = state.variables
        tau = int(vs.tau)
        taup1 = int(vs.taup1)

        if initial_temp is not None:
            set_temp_level(state, tau, initial_temp)

        T_star = interior(vs.temp[..., tau]).copy()
        model.step(state)
        T_phi = interior(vs.temp[..., taup1]).copy()
        return T_star, T_phi
    finally:
        os.chdir(HERE)
        shutil.rmtree(workdir, ignore_errors=True)


def l2_norm(x, weight=None):
    if weight is None:
        return float(np.sqrt(np.sum(x**2)))
    return float(np.sqrt(np.sum(weight * x**2)))


def main():
    mask_t = get_mask_t()
    weight3 = np.broadcast_to(COST[np.newaxis, :, np.newaxis], SHAPE)  # cos(latitude), per row j

    T_0 = temperature_from_restart(INIT_STATE_FILE).reshape(SHAPE)
    norm_T0_unw = l2_norm(T_0)
    norm_T0_w = l2_norm(T_0, weight3)
    print(f"norm(T_0), Init_state.restart.h5: unweighted = {norm_T0_unw:.6e}, latitude-weighted = {norm_T0_w:.6e}")

    cases = [
        ("spinup_min_0090.restart.h5, own temperature", os.path.join(CONFIG_DIR, "spinup_min_0090.restart.h5"), None),
        ("spinup_200_72000.restart.h5, own temperature", os.path.join(CONFIG_DIR, "spinup_200_72000.restart.h5"), None),
        (
            "spinup_200_72000.restart.h5, replaced by steady_state_temperature.nc",
            os.path.join(CONFIG_DIR, "spinup_200_72000.restart.h5"),
            os.path.join(HERE, "steady_state_temperature.nc"),
        ),
        (
            "spinup_min_0090.restart.h5, replaced by linear_solve_temperature_spinup_min_0090.nc",
            os.path.join(CONFIG_DIR, "spinup_min_0090.restart.h5"),
            os.path.join(HERE, "linear_solve_temperature_spinup_min_0090.nc"),
        ),
    ]

    print(f"\n{'case':75s} {'unweighted':>12s} {'lat-weighted':>14s}")
    for label, restart_file, temp_file in cases:
        initial_temp = load_temperature_field(temp_file) if temp_file is not None else None
        T_star, T_phi = step_temperature(restart_file, initial_temp=initial_temp)
        diff = T_phi - T_star

        score_unw = l2_norm(diff) / (l2_norm(T_star) + norm_T0_unw)
        score_w = l2_norm(diff, weight3) / (l2_norm(T_star, weight3) + norm_T0_w)

        print(f"{label:75s} {score_unw:12.6e} {score_w:14.6e}")


if __name__ == "__main__":
    main()
