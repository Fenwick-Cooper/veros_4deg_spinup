#!/usr/bin/env python3
"""
Decompose the u-momentum tendency, day by day, into its five physical pieces --
Coriolis, wind forcing, advection, (baroclinic) pressure gradient, and friction
(vertical + TEM + horizontal combined) -- for the temperature-clamped-to-the-wrong-
linear-solve-estimate run, over the last few days of its 3-day oscillation, to see which
term's own value actually oscillates (as opposed to being merely large but steady).

This instruments Veros's own momentum() driver (veros/core/momentum.py) by replicating
its exact call sequence by hand (tend_coriolisf, tend_tauxyf, momentum_advection,
friction.friction, then solve_streamfunction's own two pieces, prepare_forcing and
barotropic_velocity_update), taking a snapshot of vs.du after each stage. This changes
nothing about the physics or the order of operations -- it only adds snapshots in
between steps that Veros already takes.

Run in the `veros` conda environment:
    python decompose_u_tendency.py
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
N_INSTRUMENTED_DAYS = 3  # decompose the last N days by hand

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


from veros import veros_routine


@veros_routine
def instrumented_step(state, model, out):
    """Replicates veros.veros.Veros.step()'s body for the momentum part only, with
    snapshots taken between each physical term; everything else (thermodynamics,
    diagnostics, time-level rotation) is delegated to the real step() machinery by
    calling it immediately afterward is NOT safe (it would redo momentum) -- so instead
    this fully replicates step(), term by term, using Veros's own kernel functions.
    Decorated with @veros_routine (like step() itself) so vs.update() is allowed; a
    veros_routine cannot return a value, so results are written into `out` instead."""
    from veros import restart
    from veros.core import idemix, eke, tke, momentum, thermodynamics, advection, utilities, isoneutral, numerics
    from veros.core.external import solve_stream
    from veros.core.external.solvers import get_linear_solver
    from veros.core.operators import update, at

    vs = state.variables
    settings = state.settings

    with state.timers["diagnostics"]:
        restart.write_restart(state)

    with state.timers["main"]:
        with state.timers["forcing"]:
            model.set_forcing(state)

        with state.timers["eke"]:
            eke.set_eke_diffusivities(state)
        with state.timers["tke"]:
            tke.set_tke_diffusivities(state)

        with state.timers["momentum"]:
            # --- instrumented replica of momentum.momentum(state) ---
            vs.update(momentum.tend_coriolisf(state))
            snap_cor = interior(np.array(vs.du[..., vs.tau])).copy()

            vs.update(momentum.tend_tauxyf(state))
            snap_wind = interior(np.array(vs.du[..., vs.tau])).copy()

            vs.update(momentum.momentum_advection(state))
            snap_adv = interior(np.array(vs.du[..., vs.tau])).copy()

            with state.timers["friction"]:
                from veros.core import friction as friction_module

                friction_module.friction(state)
            snap_mix = interior(np.array(vs.du_mix)).copy()

            with state.timers["pressure"]:
                state_update, (forc, uloc, vloc) = solve_stream.prepare_forcing(state)
                vs.update(state_update)
                snap_pressure = interior(np.array(vs.du[..., vs.tau])).copy()

                linear_solver = get_linear_solver(state)
                linear_sol = linear_solver.solve(state, forc, vs.dpsi[..., vs.taup1])
                vs.dpsi = update(vs.dpsi, at[..., vs.taup1], linear_sol)
                vs.update(solve_stream.barotropic_velocity_update(state, uloc=uloc, vloc=vloc))

        with state.timers["thermodynamics"]:
            thermodynamics.thermodynamics(state)

        if settings.enable_eke or settings.enable_tke or settings.enable_idemix:
            with state.timers["advection"]:
                advection.calculate_velocity_on_wgrid(state)

        with state.timers["eke"]:
            if settings.enable_eke:
                eke.integrate_eke(state)
        with state.timers["tke"]:
            if settings.enable_tke:
                tke.integrate_tke(state)

        with state.timers["boundary_exchange"]:
            vs.u = utilities.enforce_boundaries(vs.u, settings.enable_cyclic_x)
            vs.v = utilities.enforce_boundaries(vs.v, settings.enable_cyclic_x)
            if settings.enable_tke:
                vs.tke = utilities.enforce_boundaries(vs.tke, settings.enable_cyclic_x)
            if settings.enable_eke:
                vs.eke = utilities.enforce_boundaries(vs.eke, settings.enable_cyclic_x)

        with state.timers["momentum"]:
            momentum.vertical_velocity(state)

    model.after_timestep(state)

    with state.timers["diagnostics"]:
        if not numerics.sanity_check(state):
            raise RuntimeError("solution diverged")
        isoneutral.isoneutral_diag_streamfunction(state)
        from veros import diagnostics as diag_module

        diag_module.diagnose(state)
        diag_module.output(state)

    vs.taum1, vs.tau, vs.taup1 = vs.tau, vs.taup1, vs.taum1
    vs.itt = vs.itt + 1
    vs.time = vs.time + settings.dt_tracer

    out.update(
        {
            "coriolis": snap_cor,
            "wind": snap_wind - snap_cor,
            "advection": snap_adv - snap_wind,
            "pressure_gradient": snap_pressure - snap_adv,
            "friction": snap_mix,
        }
    )


def main():
    total_stop_day = baseline_stop_day()
    n_days = total_stop_day - WARMUP_DAYS
    n_plain_days = n_days - N_INSTRUMENTED_DAYS

    log = open(os.path.join(HERE, "decompose_u_tendency.log"), "w", buffering=1)

    def say(msg):
        print(msg)
        log.write(msg + "\n")

    model = setup_model("decompose_u_tendency", FRESH_RESTART_FILE, n_days)
    state = model.state

    frozen_values = {"temp": read_full(LINSOLVE_RESTART_FILE, "temp")}
    clamp = make_clamper(frozen_values)
    clamp(state)

    say(f"Running {n_plain_days} plain days, then instrumenting the final {N_INSTRUMENTED_DAYS} days...")

    X0_u = interior(read_full(os.path.join(CONFIG_DIR, "Init_state.restart.h5"), "u"))
    with h5py.File(os.path.join(CONFIG_DIR, "Init_state.restart.h5"), "r") as f:
        tau0 = int(f["core/tau"][()])
    X0_u = X0_u[..., tau0] if X0_u.ndim == 4 else X0_u
    norm_X0_u = l2_norm(X0_u)

    tau = int(state.variables.tau)
    u_star = interior(np.array(state.variables.u[..., tau])).copy()

    for day in range(1, n_plain_days + 1):
        model.step(state)
        clamp(state)
        tau_after = int(state.variables.tau)
        u_phi = interior(np.array(state.variables.u[..., tau_after])).copy()
        u_star = u_phi

    results = {}
    scores = {}
    for day in range(n_plain_days + 1, n_days + 1):
        terms = {}
        instrumented_step(state, model, terms)
        clamp(state)
        tau_after = int(state.variables.tau)
        u_phi = interior(np.array(state.variables.u[..., tau_after])).copy()
        score_u = l2_norm(u_phi - u_star) / (l2_norm(u_star) + norm_X0_u)
        scores[day] = score_u
        u_star = u_phi

        results[day] = {k: l2_norm(v) for k, v in terms.items()}
        say(f"day {day}: score_u={score_u:.6e}  " + "  ".join(f"{k}={v:.6e}" for k, v in results[day].items()))

    say(f"\nValidation: reproduced score_u on the final instrumented day = {scores[n_days]:.6e} "
        f"(official CSV value: 3.162992e-02)")

    say("\n=== Summary: L2 norm of each term's raw tendency, by day ===")
    terms_order = ["coriolis", "wind", "advection", "pressure_gradient", "friction"]
    say("day      " + "  ".join(f"{t:>18s}" for t in terms_order))
    for day, vals in results.items():
        say(f"{day:5d}    " + "  ".join(f"{vals[t]:18.6e}" for t in terms_order))

    np.savez(
        os.path.join(HERE, "decompose_u_tendency_results.npz"),
        **{f"day_{d}_{t}": results[d][t] for d in results for t in terms_order},
    )
    log.close()


if __name__ == "__main__":
    main()
