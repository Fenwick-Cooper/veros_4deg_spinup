#!/usr/bin/env python3
"""
Re-run the temperature-clamped-to-the-wrong-linear-solve-estimate trajectory
(jumpstart_clamped_wrong_temp.py), capturing the full 3D u field (interior, all 15
levels) at the last 5 days, to:
  (a) find which vertical level contributes most to the u score oscillation, and
  (b) save the 2D (x,y) u field at that level for 4 consecutive days, for plotting.

Run in the `veros` conda environment:
    python capture_clamped_fields.py
"""

import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
FRESH_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_fresh.restart.h5")
LINSOLVE_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_linsolve.restart.h5")
BASELINE_CSV = os.path.join(HERE, "score_timeseries.csv")
WARMUP_DAYS = 4 * 360
N_CAPTURE_DAYS = 8  # capture the full field for the last N days (enough for a lag-3 check)

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)


def read_full(restart_file, name):
    with h5py.File(restart_file, "r") as f:
        return np.array(f[f"core/{name}"])


def interior(a):
    a = np.asarray(a)
    if a.ndim == 3:
        return a[2:-2, 2:-2, :]
    return a[2:-2, 2:-2]


def l2_norm(x):
    return float(np.sqrt(np.sum(np.asarray(x) ** 2)))


def baseline_stop_day():
    import csv

    with open(BASELINE_CSV) as f:
        rows = list(csv.DictReader(f))
    return int(rows[-1]["day"])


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
    total_stop_day = baseline_stop_day()
    n_days = total_stop_day - WARMUP_DAYS

    model = setup_model("jumpstart_clamped_capture", FRESH_RESTART_FILE, n_days)
    state = model.state

    frozen_values = {"temp": read_full(LINSOLVE_RESTART_FILE, "temp")}
    clamp = make_clamper(frozen_values)
    clamp(state)

    tau = int(state.variables.tau)
    u_star = interior(state.variables.u[..., tau]).copy()

    captured = {}  # day -> (90,40,15) u field
    capture_from_day = n_days - N_CAPTURE_DAYS + 1

    for day in range(1, n_days + 1):
        model.step(state)
        clamp(state)
        tau_after = int(state.variables.tau)
        u_phi = interior(state.variables.u[..., tau_after]).copy()

        if day >= capture_from_day:
            captured[day] = u_phi.copy()

        u_star = u_phi

    print(f"Captured days: {sorted(captured.keys())}")
    np.savez(
        os.path.join(HERE, "clamped_u_fields_last5days.npz"),
        **{f"day_{d}": arr for d, arr in captured.items()},
    )
    print("saved clamped_u_fields_last5days.npz")

    # sanity check: does the recaptured trajectory reproduce the official score_u at the
    # last day (0.0316299182, from jumpstart_clamped_wrong_temp.csv)?
    import h5py

    X0_u = interior(read_full(
        os.path.join(CONFIG_DIR, "Init_state.restart.h5"), "u"
    )[..., int(h5py.File(os.path.join(CONFIG_DIR, "Init_state.restart.h5"), "r")["core/tau"][()])])
    norm_X0_u = float(np.sqrt(np.sum(X0_u**2)))
    days_sorted = sorted(captured.keys())
    d_last, d_prev = days_sorted[-1], days_sorted[-2]
    diff_last = captured[d_last] - captured[d_prev]
    score_u_reproduced = float(np.sqrt(np.sum(diff_last**2))) / (
        float(np.sqrt(np.sum(captured[d_prev] ** 2))) + norm_X0_u
    )
    print(f"\nReproduced score_u at day {d_last} = {score_u_reproduced:.6e} "
          f"(official CSV value: 3.162992e-02)")

    # per-layer contribution to the day-to-day difference, using the last two captured days
    diff = captured[d_last] - captured[d_prev]
    per_layer = np.sqrt(np.sum(diff**2, axis=(0, 1)))
    print(f"\nPer-layer L2 norm of (day {d_last} - day {d_prev}) u-difference:")
    for k in range(diff.shape[2]):
        marker = "  <== largest" if k == int(np.argmax(per_layer)) else ""
        print(f"  k={k:2d}  {per_layer[k]:.6e}{marker}")
    print(f"\nDominant layer (0-indexed, k=14 is surface): k={int(np.argmax(per_layer))}")

    # lag-3 check: if the score is exactly 3-day periodic, day d_last - (d_last - 3) should
    # be small, like a same-phase comparison, not like a 1-day difference
    d_lag3 = d_last - 3
    if d_lag3 in captured:
        diff_lag3 = captured[d_last] - captured[d_lag3]
        print(f"\n||u(day {d_last}) - u(day {d_lag3})|| (lag 3) = {np.sqrt(np.sum(diff_lag3**2)):.6e}")
        print(f"||u(day {d_last}) - u(day {d_prev})|| (lag 1) = {np.sqrt(np.sum(diff_last**2)):.6e}")


if __name__ == "__main__":
    main()
