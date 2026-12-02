#!/usr/bin/env python3
"""
Plot the equilibration scores from equilibration_experiment.py (exp1, exp2), alongside
the original direct-integration temperature score (score_timeseries.csv) for comparison.

Run with a Python that has matplotlib (not necessarily the `veros` environment):

    python3 plot_equilibration.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 1e-5


def read_csv(path, day_col="day"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    days = [int(r[day_col]) for r in rows]
    cols = {k: [float(r[k]) for r in rows] for k in rows[0] if k not in (day_col, "wall_time_s")}
    return days, cols


def main():
    # --- Experiment 1: temperature fixed, dynamics free -----------------------------
    days1, cols1 = read_csv(os.path.join(HERE, "equilibration_exp1.csv"))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in ["u", "v", "tke", "eke", "psi"]:
        key = f"score_{name}"
        ax.plot(days1, cols1[key], label=name, linewidth=1.2)
    ax.axhline(THRESHOLD, color="k", linestyle="--", linewidth=1, label=r"$10^{-5}$ threshold")
    ax.set_yscale("log")
    ax.set_xlabel("model day")
    ax.set_ylabel("score")
    ax.set_title("Experiment 1: temperature fixed at spinup_200_72000 equilibrium,\nu, v, tke, eke, psi free from Init_state")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "equilibration_exp1.png"), dpi=150)
    plt.close(fig)

    # --- Experiment 2: temperature free, dynamics fixed, vs. the original baseline ---
    days2, cols2 = read_csv(os.path.join(HERE, "equilibration_exp2.csv"))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(days2, cols2["score_temp"], label="temperature (dynamics fixed at equilibrium)", linewidth=1.4, color="tab:red")

    baseline_path = os.path.join(HERE, "score_timeseries.csv")
    if os.path.exists(baseline_path):
        days_b, cols_b = read_csv(baseline_path)
        ax.plot(
            days_b,
            cols_b["score_unweighted"],
            label="temperature (direct integration from Init_state, dynamics also evolving)",
            linewidth=1.2,
            color="tab:blue",
            linestyle="--",
        )

    accelerated_path = os.path.join(HERE, "accelerated_spinup_phase2.csv")
    WARMUP_DAYS = 4 * 360  # 1440 days, run before the linear solve and restart
    if os.path.exists(accelerated_path):
        days_a, cols_a = read_csv(accelerated_path, day_col="day_after_restart")
        days_a = [d + WARMUP_DAYS for d in days_a]  # total model day, for a fair comparison
        ax.plot(
            days_a,
            cols_a["score_unweighted"],
            label="temperature (linear-solve estimate after 4yr warm-up, restarted)",
            linewidth=1.2,
            color="tab:green",
            linestyle="-.",
        )

    ax.axhline(THRESHOLD, color="k", linestyle=":", linewidth=1, label=r"$10^{-5}$ threshold")
    ax.set_yscale("log")
    ax.set_xlabel("model day")
    ax.set_ylabel("score")
    ax.set_title("Experiment 2: temperature equilibration with an ideal (fixed) circulation,\nvs. direct integration from Init_state.restart.h5")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "equilibration_exp2.png"), dpi=150)
    plt.close(fig)

    print("Saved equilibration_exp1.png and equilibration_exp2.png")


if __name__ == "__main__":
    main()
