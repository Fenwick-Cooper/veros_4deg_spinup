# Archived scripts

Scripts from the competition work (13-23 November 2026) that are not part of the submitted
entry, in five subdirectories: `superseded/`, `clamped_oscillation/`, `one_step_tests/`,
`kappaH/` and `newton_krylov_anderson/` (the sections below). They are kept exactly as they
were written, in the original working directory ("spin-up coefficients"), so they do not use
`code/paths.py` and will not run from here without changing their paths. They expected:

- their own inputs and outputs in the directory holding the script (`HERE`);
- `Init_state.restart.h5` and `spinup_200_72000.restart.h5` in `../spin-up-veros-config`;
- `build_advection_matrix.py`, `build_vertical_mixing_matrix.py` and
  `solve_steady_state_temperature.py` on the Python path (now in `code/matrices/` and
  `code/steady_state/`; importing `code/paths.py` puts them on the path).

`spinup_200_72000.restart.h5` (year 200 of the competition's `Example_run_Veros.py`) has the
same model state as `reference_y0200.restart.h5` (`paths.T200_FILE`); only Veros's averaging
diagnostics in the file differ. `Init_state.restart.h5` is `paths.INIT_FILE`.

Inputs that are not produced by the submitted code are in `data/intermediate/archive/`
(ignored by git): `steady_state_temperature.nc`,
`linear_solve_temperature_spinup_min_0090.nc` and `spinup_min_0090.restart.h5`. The outputs
of these scripts (CSV, logs, NPZ) are in `data/intermediate/` of the submitted working copy,
`veros_4deg_spinup`.

## `superseded/`: earlier versions of scripts in `code/`

| Script | Replaced by | Difference |
|---|---|---|
| `equilibration_experiment.py` | `experiments/equilibration/equilibration_experiment_fixed.py` | the clamped fields were read from all three stored time levels; their small differences gave a spurious 3-day ripple |
| `jumpstart_clamped_wrong_temp.py` | `experiments/equilibration/jumpstart_clamped_wrong_temp_fixed.py` | paths and output names at least; not fully compared |
| `plot_equilibration.py` | `experiments/equilibration/plot_equilibration_experiments.py` | |
| `accelerated_spinup_linear_solve.py` | `make_4yr_restarts.py`, `patch_dtemp_and_verify.py`, `jumpstart_variable_scores_dtemp.py` (all in `experiments/equilibration/`) | patched the temperature but not its stored tendency (`dtemp`), which gave a shock |

## `clamped_oscillation/`: diagnostics of the clamped-temperature oscillation

Clamping temperature to the (wrong) linear-solve estimate makes u and v oscillate. These
looked for the cause:

- `capture_clamped_fields.py`: the 3D u field over the last 5 days, and the level that
  dominates the u score
- `check_temp_tendency_zero.py`: confirms clamping holds temperature exactly fixed
- `decompose_u_tendency.py`: splits the u tendency into Coriolis, wind, advection, pressure
  gradient and friction, by replicating Veros's `momentum()` call sequence
- `check_spinup200_uv_oscillation.py`: the day-to-day u, v scores at the end of the 200-year
  run, for comparison
- `check_4yr_apples_to_apples_dtemp.py`: the one-step comparison with the `dtemp`-patched restart
- `jumpstart_clamped_wrong_temp_with_psi.py`: the clamped run, also scoring psi

## `one_step_tests/`: one-step score tests

- `compute_normalized_score.py`: the normalised one-step score for four restart and
  temperature combinations
- `compute_step_rms.py`: RMS change of temperature over one Veros step, with or without a
  substituted temperature field

## `kappaH/`: vertical diffusivity

- `extract_kappaH.py`: kappa_H of the 4-year warm-up, top and middle levels, using
  `kappaH_from_restart` from `code/matrices/build_vertical_mixing_matrix.py`; writes `kappaH_top.npz`
- `plot_kappaH.py`, `plot_kappaH_mid.py`: maps of the two levels

## `newton_krylov_anderson/`

- `test_common.py`: checks of `code/newton_krylov_anderson/common.py` (snapshot and restore
  reproduce a run exactly; cost of a patch; linearity of finite-difference Jacobian-vector
  products). From the pre-merge `newton_krylov_anderson/solvers/` (23 November); it expects
  to sit next to `common.py`.
