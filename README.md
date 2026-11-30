# lisf-noahmp-jax

Noah-MP 5.0 from NASA's Land Information System Framework (LISF 7.8, Fortran), rewritten in JAX and checked against the real Fortran LIS. A research prototype by one person with an AI assistant; it has not been reviewed by anyone who knows LIS or Noah-MP. Delivered as a tarball.

## Two ways in
- **You already run LIS and have a `lis.config`:** go to "If you already run LIS" below. Your configuration file is the input; there is no new format.
- **You want to see it work first:** go to "Start here" (the 5-day example).

## If you already run LIS
The port reads the same `lis.config` that LIS reads (plus the same parameter file from LDT and the same `NoahmpTable.TBL`), and writes LIS-style history files, so a run is set up the way you set up LIS: edit the dates, forcing directory and options in `lis.config`. The *case directory* is the directory your relative paths (parameter file, tables, forcing) refer to.
```bash
lisf-noahmp-jax-check-config -C <case directory> <your lis.config>     # first: what cannot run, what is ignored
lisf-noahmp-jax -C <case directory> <your lis.config>                  # then run
```
(From a checkout: `uv run --project <repository> <command>`.) The checker prints `ERROR` for settings the port cannot run and `IGNORED` for settings it never reads. **The run itself ignores unknown keys silently**, so check first: a key that is switched on but not read changes nothing here.

| In your `lis.config` | Supported |
|---|---|
| `Land surface model` | `Noah-MP.5.0` (4.0.1 runs through the same code but is not part of the claim) |
| `Running mode`, `Start mode` | `retrospective`; `coldstart` and `restart` |
| `Met forcing sources` | `NLDAS2 netcdf`, `NLDAS2 grib`, `MERRA2` |
| Noah-MP 5.0 physics options | most; soil configuration 1, urban 0 and irrigation 0 only; surface runoff option 5 (MMF) not ported. Full table: `docs/PORT_INVENTORY.md` section 4 |
| Ensembles, forcing perturbation, EnKF soil-moisture assimilation, HYMAP2 routing | present, **not validated against the Fortran for Noah-MP 5.0**; not in the claims below |
| Other land models, forcings, run modes, LDT, LVT, parallel (MPI) runs | not ported |

Your own case, Fortran output to compare with, and how to read the comparison: `compare_hist.py` and step 4 below. The complete list of what is and is not ported, by Fortran file and by line count, with a map in both directions between the JAX code and the Fortran: **`docs/PORT_INVENTORY.md`**.

## Start here: run it and check it (on Discover)

Everything below is in this README. Environment: Python 3.12 and `uv`, installed **on a login node** (Discover compute nodes have no access to PyPI); runs go to compute nodes with `sbatch`, not on a login node. The CPU and GPU runs are the same; the A100 is only faster. Scripts: `scripts/discover/`. They have no account line: pass yours with `sbatch -A <account>`.

### 1. Get the code and build the environment (login node, about 5 minutes)
```bash
ssh discover                                   # any Discover login node
module load python/GEOSpyD/24.11.3-0/3.12
tar xzf lisf-noahmp-jax-v0.2.2.tar.gz && cd lisf-noahmp-jax        # or: cd your clone
python3 -m venv ../uvboot && ../uvboot/bin/pip install -q uv==0.13.7
../uvboot/bin/uv sync --locked --extra test --extra gpu --extra grib      # creates ./.venv from uv.lock
```
### 2. Run the 5-day example and check it (batch job, about 2 minutes on an A100)
```bash
sbatch -A <your account> -C rome scripts/discover/example_a100.sbatch    # one A100
# or, CPU only:   sbatch -A <your account> scripts/discover/example_cpu.sbatch
squeue -u $USER                                # wait for the job; then:
tail -40 example_a100_<jobid>.out              # the last line: RESULT: PASS
```
The job runs the case and then `lisf-noahmp-jax-check reference out`, which prints one line per variable and sets the exit status (0 = PASS). `examples/sgp_5d` is a complete 5-day case (Southern Great Plains, cropped NLDAS-2 forcing, case description in its `README.md`) with the real Fortran LIS 7.8 output in `reference/`. Interactively instead: `salloc -A <account> -C rome -p gpu_a100 --gres=gpu:1 -t 1:00:00`, then `cd examples/sgp_5d; JAX_PLATFORMS=cuda ../../.venv/bin/lisf-noahmp-jax -C . $PWD/lis.config` and `../../.venv/bin/lisf-noahmp-jax-check reference out`.

**What you should see.** The run prints a `TIMING {...}` line (seconds; about 1 minute on a GPU or on CPU (we measured 52 to 67 s): most of it is the one-time compile in the first chunk, then under 0.3 s per chunk). The check prints one line per variable and ends `RESULT: PASS`. **Exit status 0 means PASS.** What the lines mean: `p99` is the 99th percentile of |JAX - Fortran| over all cells and the 20 history files, in the variable's own units, and `limit` is the value we fixed beforehand; the weather input fields (`*_f_inst`) must match exactly. The model fields are not expected to be bitwise identical (typical p99: Qle 0.01, Qh 1.1, Qg 1.4 W/m2, soil temperature 0.02 K); the `bitwise%` column of `python src/lisf_noahmp_jax/driver/compare_hist.py reference out` shows how many cells match exactly. **FAIL** (a variable above its limit, NaN only in the JAX run, or a balance residual worse than the Fortran's) is a result we want to hear about.

### 3. Run the test suite (batch job, about 30 minutes on CPU)
```bash
sbatch -A <your account> scripts/discover/tests_cpu.sbatch
```
The tests compare against limits fixed on the CPU, so the suite always runs on the CPU, even on a GPU node (`tests/conftest.py`; on a V100, two snow replays missed their limits by 0.0004 and 0.0008 W/m2 in absorbed solar radiation: GPU rounding, not a model error; set `LISFJAX_TEST_PLATFORM=gpu` to see it). Expect `44 passed, 2 skipped` (the 2 LDT tests skip because they need the author's raw LDT data); without `--extra grib` the 4 GRIB tests show as 1 skip and the counts are `40 passed, 3 skipped`. The step 2 job is the test of the GPU run. Any FAILED line is a result to report. `tests/README.md` says what each test covers and what it does not.

### 4. Your own case (Discover, needs the case directory of the developer who supplied it)
Not runnable from the tarball alone: it needs that developer's case directory (`lis.config.nldas2.Basic.OL`, parameter file `lis_input.nldas2.noahmp401.OL.nc`) and the NLDAS-2 GRIB forcing, plus his Fortran output to compare with. Set `DISCOVER_WORK`, `R_CASE`, `R_REF` (his `OUTPUT_Basic_OL/netcdf`; the directory that holds `SURFACEMODEL/`) and build the environment on the login node as in step 1 (the job scripts use the `.venv` of the repository you submit from and write to `$DISCOVER_WORK/jaxtest`; their `#SBATCH` lines name the author's account and QOS, so edit those for yours). Then, from the repository root, `sbatch -A <account> -C rome scripts/discover/run60d_a100.sbatch` (A100, about 4 min) or `sbatch -A <account> scripts/discover/run60d_cpu.sbatch` (16 cores, about 18 min). The job ends by printing the comparison table (`compare_hist.py`).
**What you should see:** weather input bitwise identical; p99 SWE about 0.001 mm and soil temperature about 0.005 K (table below); a few worst tiles are far larger (SWE 7.5 mm, soil T 9 K). Much larger p99 values, or NaN only in the JAX run, are a failure. Record: `docs/reports/discover_r_case_60d_20261110.md`.

### 5. CONUS 60 days (maintainers only: needs data and a Fortran build outside this package)
Configs `configs/conus_mp5_60d/`, jobs `scripts/slurm/gpu_conus_mp5_60d_*.sbatch` (submit from the repository root after `mkdir gpu_runs`); it needs the CONUS parameter file made by LDT, the NLDAS-2 forcing and LIS 7.8 built with GNU 14.2 (patches in `tools/lis_patches/`; paths: `docs/DATA_AND_PATHS.md`). Compare with `compare_hist.py` and `tools/compare/flux_compare.py`; results in `docs/reports/flux_compare_mp5_60d_20261110.md` and `flux_outliers_mp5_60d_20261111.md`. Skip this unless you are reproducing our headline speed number.

## What was found (Noah-MP 5.0, JAX minus Fortran)
| | Result |
|---|---|
| Your Discover case (1 Oct to 30 Nov 2008, 76,180 tiles, 480 files, against the 60-rank Intel LIS) | weather input bitwise identical; p99 snow water equivalent 0.0007 mm, soil temperature 0.0037 K (CPU); 0.0016 mm and 0.0055 K (A100). Worst tiles: SWE 7.5 mm, soil T 9 K, not yet examined |
| Our CONUS case (60 days, Feb to Apr 2017) | p99 SWE 0.023 mm, soil T 0.021 K; fluxes p99 Qle 0.04, Qh 0.49, Qg 0.63 W/m2 against limits 5, 10, 5 fixed beforehand |
| Largest flux differences | 650 of 18 million cell-times over 50 W/m2, all on thin near-freezing snow; replayed from the Fortran state they match to 0.002 W/m2; a 3e-5 K input nudge or float64 gives the same drift |
| Balance checks | NaN, range, energy and water-balance residuals no worse than the Fortran's |
| Speed (CONUS, 60 days, one V100: 255 s) | 172x vs 1 Fortran core (43,900 s); **12.1x vs 20-core MPI** (3,092 s, output verified identical); 8.7x vs 40-core MPI (2,207 s, but that run has wrong output in 2.7% of tiles, a fault in our GNU build) |

Details and every table: `docs/reports/`. One run per configuration; baselines are our own Fortran builds. On the developer's case, the history-file timestamps of his 60-rank Fortran job give 22 min 29 s for 1 Oct to 30 Nov 2008 (his run wrote hourly history, 1,463 files; ours 3-hourly, 480), so JAX on one A100 (253 s end to end) is about 5.3x faster; this is derived from file times of one run, not a timed benchmark.

## What it is not
Not all of LIS: no LDT/LVT, two forcings (NLDAS-2, MERRA-2), no VIC, CLM2, RUC or JULES, single process. Seasons tested: Feb to Jul 2017, one SGP year, Oct to Nov 2008. 5.0 fluxes are compared on CONUS Feb to Apr only. What is ported, file by file: `docs/PORT_INVENTORY.md`. Gate status and open items: `docs/PORT_ASSURANCE.md`. Earlier work on Noah, Mosaic, CLSM and Noah-MP 3.6 is in the git tag `archive-2026-11-16`, not in this tree.

## Layout
| Path | Purpose |
|---|---|
| `src/lisf_noahmp_jax/physics/noahmp50_jax.py` | the Noah-MP 5.0 column physics (the file to review against the Fortran); `noahmp401_jax.py` shares the driver |
| `src/lisf_noahmp_jax/driver/` | LIS-style runner: config, GRIB/netCDF forcing, parameters, history output, comparison and sanity checks |
| `examples/sgp_5d/` | self-contained case with Fortran reference output |
| `tests/` | replay tests against recorded Fortran calls, example test, balance checks (`tests/README.md`) |
| `configs/` | LIS configs of the headline runs |
| `scripts/discover/`, `scripts/slurm/` | job scripts: your case on Discover, CONUS runs and Fortran references (paths are environment variables, `docs/DATA_AND_PATHS.md`) |
| `tools/` | replay harness, patches for the Fortran build copy, comparison tools |
| `docs/` | port inventory (what is ported), assurance gates, reports, owner slides, handoff record |

## Licence
Apache-2.0 for the project's code (`LICENSE`); the Noah-MP translation is also under the UCAR Noah-MP agreement (`licenses/UCAR-Noah-MP-LICENSE.txt`): no sale, keep `NOTICE` with every copy. Working rules for contributors: `AGENTS.md`, `CONTRIBUTING.md`.
