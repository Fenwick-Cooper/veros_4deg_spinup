# Code

All scripts run with the Python environment in which Veros is installed (with its JAX
backend, if available); the plotting scripts also need matplotlib. Run them from the
repository root, e.g. `python code/reference/run_2000yr_reference.py`. The location of the Veros
source code is read from `veros_path.txt` in the repository root.

Which script produces which result is listed in the "Reproducing the results" sections of
`Description/competition/coupled_spinup.pdf` and `Description/competition/equilibration_experiments.pdf`.
Those documents are final and give the paths of the submitted version (`main`), where every
script was directly in `code/`; on this branch the scripts are in the subdirectories below.

## Directories

| Directory | Contents |
|---|---|
| `code/` | `paths.py` (every file location) and `veros_path.py` (finding the Veros source code). |
| `model/` | The Veros 4-degree setup (`global_4deg_no_cycle.py`), setting up the model from a restart file (`veros_model.py`), and putting a solution into a running model (`patch_state.py`). |
| `matrices/` | The sparse matrices of each term of the Veros equations: tracer advection, vertical mixing, isoneutral (Redi) diffusion, GM skew diffusion, the linear momentum problem, and a full temperature time step combining them (`Description/competition/veros_discretisation.pdf`). |
| `matrices/tests/` | Tests of each matrix against Veros itself; `capture_momentum_state.py` makes the states that `test_momentum_matrix.py` needs. |
| `steady_state/` | The steady-state temperature problem: with frozen velocities (`solve_steady_state_temperature.py`) and with the circulation responding to temperature (`coupled_temperature_velocity.py`, `solve_coupled_steady_state.py`). |
| `spinup/` | The accelerated spin-up from the initial state (`spinup_from_init.py`, the method of the entry) and its figures. |
| `competition/` | The two spin-up scripts of the entry, which call `spinup/spinup_from_init.py`. |
| `reference/` | Conventional Veros: the 2000-year reference run in double and single precision, its analysis and figures, the distance of any state from it, and the daily score of a run from the initial state. |
| `experiments/equilibration/` | Which part of the model equilibrates faster, the 4-year warm-up and linear-solve jump starts, and the initial-state diagnosis (`Description/competition/equilibration_experiments.pdf`). |
| `experiments/ablation/` | Leaving out each matrix of the frozen-velocity solve in turn. |
| `experiments/linearity/` | Whether the settled circulation is linear in temperature. |
| `experiments/coupled_restart/` | Restarting Veros from the coupled solve. |
| `newton_krylov_anderson/` | Anderson acceleration and Newton–Krylov, for comparison (`Description/competition/method_comparison.pdf`; see its README). |
| `archive/` | Exploratory scripts from the competition work, kept as written (see its README). |

A script imports `paths` before anything else from `code/`; importing it puts `code/` and the
subdirectories that hold shared modules (`paths.SOURCE_DIRS`) on the Python path, so modules
in different subdirectories import one another by name. A new subdirectory of shared modules
must be added to `SOURCE_DIRS`, and module names must be unique across them.

## Data

| Path | Contents |
|---|---|
| `data/input/` | The competition's files: `Init_state.restart.h5` and the forcing files. Read only. |
| `data/intermediate/` | Written by the scripts: daily scores (CSV), saved fields and matrices (NPZ), logs, the 2000-year run's snapshots and analysis. Veros also runs here. |
| `data/veros_restart/` | Restart files written by the scripts, among them the 2000-year run's restart every 100 years (`reference_2000yr/reference_y0200.restart.h5` is T<sub>200</sub>, `reference_y2000.restart.h5` is T<sub>2000</sub>). |
| `data/plots/` | Figures not used by the documents. |
| `Description/competition/plots/` | The figures of the submitted documents, written there by the plotting scripts. |

T<sub>200</sub> (`spinup_200_72000.restart.h5` in the documents) is identical to year 200 of
the 2000-year reference run, so the scripts that use it need that run
(`reference/run_2000yr_reference.py`) to have reached year 200.
