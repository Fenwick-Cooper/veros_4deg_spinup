#!/usr/bin/env python3
"""
From a restart file, run one real Veros time step and compute the RMS difference
between the temperature field at initialisation (tau) and the temperature field one
step later (taup1), over ocean cells.

Then repeat, but first substitute a temperature field read from a NetCDF file (such as
one written by solve_steady_state_temperature.py) for the restart's own initial (tau)
temperature field, leaving everything else (velocities, salinity, the advection history
dtemp, kappaH, ...) as in the restart.

Run in the `veros` conda environment:

    python compute_step_rms.py [restart_file [temperature_netcdf_file]]

defaults to spinup_200_72000.restart.h5 and steady_state_temperature.nc in this directory.
"""

import os
import shutil
import sys
import tempfile

import h5netcdf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
DEFAULT_RESTART_FILE = os.path.join(CONFIG_DIR, "spinup_200_72000.restart.h5")
DEFAULT_TEMPERATURE_FILE = os.path.join(HERE, "steady_state_temperature.nc")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)
from build_advection_matrix import SHAPE, get_mask_t  # noqa: E402


def veros_model(restart_file):
    from global_4deg_no_cycle import GlobalFourDegreeSetup

    workdir = tempfile.mkdtemp(prefix="veros_step_rms_")
    for name in ("forcing_4deg_global_annual_mean.nc", "ecmwf_4deg_monthly_nc4.nc"):
        os.symlink(os.path.join(CONFIG_DIR, name), os.path.join(workdir, name))
    os.symlink(restart_file, os.path.join(workdir, "restart.h5"))
    os.chdir(workdir)

    model = GlobalFourDegreeSetup("step_rms", 86400.0, "./restart.h5", restart_mode=True)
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


def ocean_rms(diff, mask_t):
    ocean = mask_t.ravel() > 0
    return float(np.sqrt(np.mean(diff.ravel()[ocean] ** 2)))


def run_experiment(label, restart_file, initial_temp=None):
    print(f"\n=== {label} ===")
    model, workdir = veros_model(restart_file)
    state = model.state
    try:
        vs = state.variables
        tau = int(vs.tau)
        taup1 = int(vs.taup1)
        mask_t = get_mask_t()

        if initial_temp is not None:
            set_temp_level(state, tau, initial_temp.reshape(SHAPE))

        T_before = interior(vs.temp[..., tau]).copy()

        model.step(state)

        T_after = interior(vs.temp[..., taup1]).copy()

        rms = ocean_rms(T_after - T_before, mask_t)
        print(f"  RMS(T_after - T_before) over ocean cells = {rms:.6e} degC")
        return rms
    finally:
        os.chdir(HERE)
        shutil.rmtree(workdir, ignore_errors=True)


def load_temperature_field(path):
    with h5netcdf.File(path, "r") as f:
        T = np.array(f.variables["temp"])
    T = np.where(np.isnan(T), 0.0, T)  # land cells (NaN in the file) -> 0, as in the restart
    return T


def main():
    restart_file = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESTART_FILE
    temperature_file = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TEMPERATURE_FILE
    restart_name = os.path.basename(restart_file)
    temperature_name = os.path.basename(temperature_file)

    rms_restart = run_experiment(f"{restart_name}, own initial temperature", restart_file)

    T_new = load_temperature_field(temperature_file)
    rms_new = run_experiment(
        f"{restart_name}, initial temperature replaced by {temperature_name}",
        restart_file,
        initial_temp=T_new,
    )

    print("\nSummary")
    print(f"  {restart_name}'s own temperature:        RMS = {rms_restart:.6e} degC")
    print(f"  {temperature_name} substituted:          RMS = {rms_new:.6e} degC")


if __name__ == "__main__":
    main()
