# Solver and data-generation source

This directory contains the finite-element solvers and dataset generators used for the manuscript. The files were copied verbatim from the Ubuntu WSL working tree `/home/wjh/nc_run/` on 2026-12-17.

The repository contains source code only. Mesh snapshots, `.npy` field arrays, logs, plots, generated datasets, caches, and experiment backups are intentionally excluded.

## Contents

| Path | Purpose |
|---|---|
| `Solver/BoussinesqFlow/boussinesq.py` | Standalone Boussinesq solver used for direct verification |
| `Solver/CompressibleFlow/compressible.py` | Standalone low-Mach compressible solver used for direct verification |
| `DataGeneration/genData.py` | Baseline randomized-wall 2D Boussinesq-compressible pair generator |
| `DataGeneration/genData_stochastic_fourierBC.py` | Production 2D generator used for the main 627-pair dataset and its extensions |
| `DataGeneration/genData_3d.py` | 3D paired generator used for the 33-sample consistency check |
| `DataGeneration/generate_dataset.sh` | Earlier batch wrapper retained for provenance |
| `VisualizeResults/visualization.py` | Output helper imported by the standalone solvers |
| `environment-fx.yml` | Conda environment matching the manuscript calculations |
| `run_smoke.sh` | Small one-sample 2D Boussinesq-compressible check |

## Environment

The manuscript calculations used Linux, MPI and FEniCSx:

- Python 3.12.15
- FEniCSx/dolfinx 0.7.3
- UFL 2023.2.0
- PETSc 3.20.6 and petsc4py 3.20.5
- mpi4py 3.1.6 with MPICH 4.3.2
- NumPy 1.26.4, SciPy 1.17.1 and Matplotlib 3.10.9

Create the environment with:

```bash
conda env create -f solver/environment-fx.yml
conda activate fx
```

Micromamba users can use the same file:

```bash
micromamba create -f solver/environment-fx.yml
micromamba activate fx
```

## Smoke test

Run one small paired case at 16 x 16 resolution:

```bash
bash solver/run_smoke.sh /tmp/nc_smoke
```

The script writes one sample under `/tmp/nc_smoke/`. It checks that both the Boussinesq and low-Mach systems assemble, solve, and store fields. Delete `/tmp/nc_smoke/` after inspection.

## Production commands

The batch launchers under `code/dataset/` preserve the command-line protocol used in the paper. They assume the original WSL layout `~/nc_run/` and the environment executable `~/micromamba/envs/fx/bin/python`.

On a new WSL or cloud machine, point those paths at this checkout:

```bash
REPO=/path/to/Algorithms-instead-of-simulations
mkdir -p "$HOME/nc_run"
ln -sfn "$REPO/solver/DataGeneration" "$HOME/nc_run/DataGeneration"
ln -sfn "$REPO/solver/Solver" "$HOME/nc_run/Solver"
ln -sfn "$REPO/solver/VisualizeResults" "$HOME/nc_run/VisualizeResults"
```

Before running a full batch, adjust the Python executable or environment prefix used by the relevant launcher and set the desired output directory. Full batches are computational jobs and should not be run as part of a repository smoke test.

The main 2D production generator is:

```bash
python solver/DataGeneration/genData_stochastic_fourierBC.py --help
```

The 3D generator is:

```bash
python solver/DataGeneration/genData_3d.py --help
```

## Output convention

Each generated sample is written to its own directory and contains normalized NumPy fields plus `meta.json`. The batch scripts use `--skip_existing 1` so completed samples can be resumed. Dataset archives and generated fields belong in an external storage location or release deposit, not in this Git repository.
