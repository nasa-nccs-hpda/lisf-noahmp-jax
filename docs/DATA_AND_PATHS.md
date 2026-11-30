# Paths and variables for the maintainer scripts

Only needed to reproduce our Fortran reference runs and the CONUS benchmarks (`README.md`, step 5). Not needed to run the example or your own case. The repository holds no machine-specific path: scripts read the variables below.

## 1. What is outside the repository

| Variable (export before use) | What it is | Value |
|---|---|---|
| `LISF_RUN` | case directories (`conus_mp5_60d`, `conus_mp5_mpi`, ...), input links, NLDAS-2 forcing, LDT outputs, and the Fortran binaries (`LIS_mp_clean`, ...) | your case directory (the author's was a private directory) |
| `LISF_ENV` | script that sets up GNU 14.2 and the libraries (ESMF mpiuni, NetCDF, HDF) for running the Fortran binaries | `$LISF_DEPS/env_lis.sh`, with `LISF_DEPS` = directory of the GNU 14.2 dependency build |
| `CONDA_BIN`, `JAX_ENV` | conda executable and the JAX environment (`graphcast-env`: jax 0.5.3, Python 3.10) | path of your conda executable (a module or your own install) |
| (not read by the runner) build copy of LIS and LDT with patches and dump hooks | `LISF_BUILD` = directory holding `{lis,ldt}`; rebuild with `lis_patches/env_lis.sh` and `make` in `lis/make`; restore the hooks with `\cp -f` from the repo before rebuilding |
| public LIS data | parameters (the LDT inputs) | `/css/lisdata-pub/data` |


## 2. What the CONUS runs read

* `conus_mp5_60d`: `INPUT/` (NLDAS-2 forcing, output list), the CONUS parameter file made by LDT, the Fortran binary built from LIS 7.8 (GNU 14.2, serial), configs in `configs/conus_mp5_60d/`.
* `conus_mp5_mpi`: the MPI build of the same LIS, configs in `configs/conus_mp5_mpi/`.
* Sizes were not measured. The smallest subset that reproduces one case was not determined.

## 3. Cluster facts (Discover)

* A100 GPU nodes: `--partition=gpu_a100 -C rome --gres=gpu:1`. CPU nodes: `--partition=compute --constraint=mil`. Compute nodes have no access to PyPI: build the Python environment on a login node (`README.md`, step 1).
* Pass your account with `sbatch -A <account>`; the job scripts in `scripts/discover/` carry none (the older `scripts/slurm/` and `run60d_*` scripts name the author's account and QOS: edit them).
* Timing pairs need exclusive nodes; compare timings only between runs on the same node type.

Other variables the scripts and tools read (none has a default; the repository holds no machine-specific path): `LISFJAX_REPO` (this repository's root), `INTEL_BIN` (Intel compiler `bin` for `tools/baseline`), `F64_SRC` (float64 copy of `src`, `scripts/slurm/gpu_conus_mp5_f64_2d.sbatch`), and on Discover `DISCOVER_WORK` (your scratch directory) `R_CASE` (the directory of the developer's case) and `R_REF` (his Fortran history output, the directory holding `SURFACEMODEL/`, used by `scripts/discover/run60d_*.sbatch` to print the comparison). Files under `docs/reports/` and `docs/LOG.md` are run records and keep the paths of the day they were written.
