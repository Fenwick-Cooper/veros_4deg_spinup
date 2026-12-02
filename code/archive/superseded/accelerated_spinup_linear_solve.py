#!/usr/bin/env python3
"""
Test whether a linear-solve "jump start" can reach the score-1e-5 threshold in fewer
model days and/or less wall time than plain integration from Init_state.restart.h5
(score_timeseries_from_init_state.py).

Procedure, exactly as requested:
  1. Run Veros for 4 model years (1440 days, 360-day years) from Init_state.restart.h5,
     and write the resulting state to a restart file.
  2. Build A_T and b (solve_steady_state_temperature.build_A_T_and_b) from that restart
     file, and solve A_T . T = -b for the approximately-equilibrated temperature.
  3. Write that solved temperature back into the same restart file (its "tau" slot only;
     everything else -- velocities, salinity, the AB2 advection history, kappaH, ... --
     is left as the 4-year run produced it).
  4. Set up a fresh Veros model from that edited restart file ("restart the model") and
     run it, exactly as score_timeseries_from_init_state.py does, computing the
     normalised score (against the same fixed T_0 = Init_state.restart.h5) at every day,
     until both the unweighted and latitude-weighted scores first drop below 1e-5.

Reports, for both weightings, the TOTAL model day (1440 + however many days phase 4
took) and the TOTAL wall time (warm-up run + matrix build/solve + restarted run), for a
direct comparison with score_timeseries_from_init_state.py's baseline.

Run in the `veros` conda environment (can take a few minutes):

    python accelerated_spinup_linear_solve.py
"""

import os
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
INIT_STATE_FILE = os.path.join(CONFIG_DIR, "Init_state.restart.h5")
WARMUP_RESTART_FILE = os.path.join(HERE, "warmup_0004yr.restart.h5")
WARMUP_DAYS = 4 * 360  # 1440

THRESHOLD = 1e-5
MAX_DAYS_PHASE2 = 72000
SNAP_OUT_FREQ = 86400 * 30  # same as Example_run_Veros.py

LOG_FILE = os.path.join(HERE, "accelerated_spinup.log")
CSV_FILE = os.path.join(HERE, "accelerated_spinup_phase2.csv")
SUMMARY_FILE = os.path.join(HERE, "accelerated_spinup_summary.txt")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)
from build_advection_matrix import COST, NX, NY, NZ, SHAPE, get_mask_t  # noqa: E402
from build_vertical_mixing_matrix import temperature_from_restart  # noqa: E402
from solve_steady_state_temperature import build_A_T_and_b, solve_steady_state  # noqa: E402

log = open(LOG_FILE, "w", buffering=1)


def say(msg):
    print(msg)
    log.write(msg + "\n")


def interior(a):
    return np.asarray(a)[2:-2, 2:-2, ...]


def l2_norm(x, weight=None):
    if weight is None:
        return float(np.sqrt(np.sum(x**2)))
    return float(np.sqrt(np.sum(weight * x**2)))


def setup_model(identifier, restart_file, runlen_days, snap_out_freq=SNAP_OUT_FREQ):
    from global_4deg_no_cycle import GlobalFourDegreeSetup

    os.chdir(CONFIG_DIR)
    # diagnostics refuse to overwrite an existing output file, and restart runs cannot use
    # force_overwrite (it would also apply to the restart *input*); clean up by hand so
    # re-running this script is idempotent.
    for suffix in ("averages.nc", "snapshot.nc"):
        leftover = os.path.join(CONFIG_DIR, f"{identifier}.{suffix}")
        if os.path.exists(leftover):
            os.remove(leftover)
    model = GlobalFourDegreeSetup(
        identifier,
        runlen_days * 86400.0,
        os.path.relpath(restart_file, CONFIG_DIR),
        snap_out_freq=snap_out_freq,
        restart_mode=True,
    )
    model.setup()
    os.chdir(HERE)
    return model


def phase1_warmup():
    """Run 4 model years from Init_state.restart.h5 and write the result to a restart file."""
    say(f"\n=== Phase 1: {WARMUP_DAYS} days ({WARMUP_DAYS / 360:.1f} years) from {os.path.basename(INIT_STATE_FILE)} ===")
    t0 = time.time()
    model = setup_model("warmup_4yr", INIT_STATE_FILE, WARMUP_DAYS)
    state = model.state

    for _ in range(WARMUP_DAYS):
        model.step(state)

    from veros import restart

    with state.settings.unlock():
        state.settings.restart_output_filename = WARMUP_RESTART_FILE
    restart.write_restart(state, force=True)

    wall = time.time() - t0
    say(f"Phase 1 done: wall time = {wall:.1f}s = {wall/60:.2f} min; wrote {WARMUP_RESTART_FILE}")
    return wall


def phase2_matrix_solve():
    """Build A_T, b from the warm-up restart, solve, and write the solution back into it."""
    say("\n=== Phase 2: build A_T, b and solve A_T . T = -b ===")
    t0 = time.time()

    A_T, b, T_restart = build_A_T_and_b(WARMUP_RESTART_FILE)
    mask_t = get_mask_t()
    say(f"A_T: {A_T.shape[0]} x {A_T.shape[1]}, {A_T.nnz} non-zeros")

    T_steady = solve_steady_state(A_T, b, mask_t)  # NaN on land
    ocean = mask_t.ravel() > 0

    T_write = T_restart.copy()  # keep the warm-up run's own land values
    T_write[ocean] = T_steady[ocean]
    T_write = T_write.reshape(SHAPE)

    with h5py.File(WARMUP_RESTART_FILE, "r+") as f:
        tau = int(f["core/tau"][()])
        full = np.array(f["core/temp"][:, :, :, tau])  # (94, 44, 15), includes halos
        full[2:-2, 2:-2, :] = T_write
        full[:2, 2:-2, :] = T_write[-2:, :, :]  # periodic west halo
        full[-2:, 2:-2, :] = T_write[:2, :, :]  # periodic east halo
        f["core/temp"][:, :, :, tau] = full

    wall = time.time() - t0
    say(f"Phase 2 done: wall time = {wall:.1f}s = {wall/60:.2f} min; solved temperature written to tau slot of {WARMUP_RESTART_FILE}")
    return wall


def phase3_restarted_run():
    """Restart Veros from the edited restart file and run, scoring every day until both
    thresholds are crossed (or the safety cap is reached)."""
    say(f"\n=== Phase 3: restart from the edited {os.path.basename(WARMUP_RESTART_FILE)}, run with scoring ===")
    t0 = time.time()

    model = setup_model("accelerated", WARMUP_RESTART_FILE, MAX_DAYS_PHASE2)
    state = model.state

    mask_t = get_mask_t()
    weight3 = np.broadcast_to(COST[np.newaxis, :, np.newaxis], SHAPE)
    T_0 = temperature_from_restart(INIT_STATE_FILE).reshape(SHAPE)
    norm_T0_unw = l2_norm(T_0)
    norm_T0_w = l2_norm(T_0, weight3)

    csv = open(CSV_FILE, "w", buffering=1)
    csv.write("day_after_restart,score_unweighted,score_weighted,wall_time_s\n")

    found_unw = None
    found_w = None

    tau = int(state.variables.tau)
    T_star = interior(state.variables.temp[..., tau]).copy()

    for day in range(1, MAX_DAYS_PHASE2 + 1):
        model.step(state)
        tau_after = int(state.variables.tau)
        T_phi = interior(state.variables.temp[..., tau_after]).copy()

        diff = T_phi - T_star
        score_unw = l2_norm(diff) / (l2_norm(T_star) + norm_T0_unw)
        score_w = l2_norm(diff, weight3) / (l2_norm(T_star, weight3) + norm_T0_w)

        wall = time.time() - t0
        csv.write(f"{day},{score_unw:.8e},{score_w:.8e},{wall:.2f}\n")

        if day % 100 == 0:
            say(f"day_after_restart {day:6d}  score_unweighted = {score_unw:.6e}  score_weighted = {score_w:.6e}  wall(phase3) = {wall:.1f}s")

        if found_unw is None and score_unw < THRESHOLD:
            found_unw = (day, wall)
            say(f"*** unweighted score first below {THRESHOLD:g} at day_after_restart {day} (phase 3 wall {wall:.1f}s)")

        if found_w is None and score_w < THRESHOLD:
            found_w = (day, wall)
            say(f"*** latitude-weighted score first below {THRESHOLD:g} at day_after_restart {day} (phase 3 wall {wall:.1f}s)")

        T_star = T_phi
        if found_unw is not None and found_w is not None:
            break

    csv.close()
    wall_total = time.time() - t0
    say(f"Phase 3 done: wall time = {wall_total:.1f}s = {wall_total/60:.2f} min")
    return wall_total, found_unw, found_w


def main():
    t_start = time.time()
    wall1 = phase1_warmup()
    wall2 = phase2_matrix_solve()
    wall3, found_unw, found_w = phase3_restarted_run()

    say("\n=== Summary ===")
    say(f"Phase 1 (4yr warm-up run):      {wall1:.1f}s")
    say(f"Phase 2 (build A_T, b, solve):  {wall2:.1f}s")
    say(f"Phase 3 (restarted run):        {wall3:.1f}s")

    with open(SUMMARY_FILE, "w") as f:
        for label, found in (("unweighted", found_unw), ("latitude-weighted", found_w)):
            if found is None:
                line = f"{label}: threshold {THRESHOLD:g} not reached within {MAX_DAYS_PHASE2} days after restart"
            else:
                day_after, wall_phase3 = found
                total_days = WARMUP_DAYS + day_after
                total_wall = wall1 + wall2 + wall_phase3
                line = (
                    f"{label}: score < {THRESHOLD:g} at TOTAL model day {total_days} "
                    f"({WARMUP_DAYS} warm-up + {day_after} after restart) "
                    f"= {total_days/360:.3f} x 360-day years; "
                    f"TOTAL wall time = {total_wall:.1f}s = {total_wall/60:.2f} min "
                    f"(phase1 {wall1:.1f}s + phase2 {wall2:.1f}s + phase3 {wall_phase3:.1f}s)"
                )
            say(line)
            f.write(line + "\n")

    total_wall_script = time.time() - t_start
    say(f"\nTotal script wall time: {total_wall_script:.1f}s = {total_wall_script/60:.2f} min")
    log.close()


if __name__ == "__main__":
    main()
