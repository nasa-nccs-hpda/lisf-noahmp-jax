# lisf-noahmp-jax

Noah-MP 5.0, as NASA's Land Information System (LIS 7.8) runs it, rewritten in JAX so it runs on a GPU, and checked against the real Fortran LIS. It reads the `lis.config`, parameter file, parameter table and NLDAS-2 forcing you already use and writes LIS-style history files. A research prototype by one person with an AI assistant; nobody who knows LIS or Noah-MP has reviewed the physics yet.

## In one minute

On the LIS developer's own NLDAS-2 experiment (76,180 tiles, 1 Oct to 1 Dec 2008, his `lis.config` with only the dates changed, 30-minute step, hourly history), against his 60-rank Fortran job over the same two months (22 min 30 s; his job went on to 2010 and ended at its 3-hour limit):

| | Result |
|---|---|
| Speed, one A100 | **3 min 12 s to 3 min 38 s** on later runs (compile cache on; three runs), **5 min 19 s to 5 min 27 s** on the first run (three runs): **6 to 7x** and **4.2x** the Fortran. The model step itself is 14 s; the rest is reading and writing files. |
| Agreement | weather input bit-identical; typical tile at float32 rounding level (p99: snow water equivalent 0.0017 mm, soil temperature 0.0061 K, latent heat 0.015 W/m2); rare worst tiles larger (6.6 mm, 9.6 K), in the northern snow zone |
| Coverage | everything his run uses is ported and tested; what else is ported is listed file by file in `docs/PORT_INVENTORY.md` |

Three runs of each kind; one Fortran run; the Fortran time is read from the write times of his history files, not a timed benchmark; his run wrote hourly history and so did ours. Details, caveats and the maps: `docs/USER_MANUAL.md` sections 6 and 7, `docs/reports/RESULTS.md`.

## Where to look

| You want | Read |
|---|---|
| what to do first, in order | `docs/WALKTHROUGH.md` (your first hour) |
| to run it | below |
| what each setting does, what you can change, what to expect, what to do when your experiment needs something not ported, how to use an AI agent | `docs/USER_MANUAL.md` |
| what is ported, file by file | `docs/PORT_INVENTORY.md` |
| numbers and evidence | `docs/reports/RESULTS.md` |
| what is not decided (maintainer, acceptance, support) | `docs/handoff.md` |

## Run it (Discover)

Compute nodes cannot reach PyPI, so the environment is built on a login node; runs go to compute nodes with `sbatch`. The job scripts in `scripts/discover/` carry no account: pass yours with `sbatch -A s1234` (s1234 is an example). The account is a Slurm account, not your username. List yours with `sacctmgr -nP show assoc user=$USER format=account,partition | grep gpu_a100` (A100 jobs) or `... | grep compute` (CPU jobs); use the first column. (An account without A100 access: use the CPU scripts.)

**1. Build the environment (login node, about 5 minutes).**
```bash
ssh discover                                   # any Discover login node
module load python/GEOSpyD/24.11.3-0/3.12
mkdir -p /discover/nobackup/$USER/noahmp && cd /discover/nobackup/$USER/noahmp   # not /tmp or your home: the environment is several GB
cp /panfs/ccds02/nobackup/people/gtamkin/share_testers/lisf-noahmp-jax-v0.3.8.tar.gz .   # testers; if you received it another way, copy it from there
sha256sum lisf-noahmp-jax-*.tar.gz             # must equal the checksum in the email or message; if not, stop
tar xzf lisf-noahmp-jax-*.tar.gz && cd lisf-noahmp-jax
python3 -m venv ../uvboot && ../uvboot/bin/pip install -q uv==0.13.7
../uvboot/bin/uv sync --locked --extra test --extra gpu --extra grib --extra plot      # creates ./.venv from uv.lock
```

**2. Check the install: the 5-day example (batch job, about 2 minutes).**
```bash
sbatch -A s1234 -C rome scripts/discover/example_a100.sbatch   # s1234 = your Slurm account (e.g. s1234, j1102); one A100. CPU: scripts/discover/example_cpu.sbatch
tail -40 example_a100_59490664.out                            # 59490664 = the job id sbatch printed; last line: RESULT: PASS
```
It runs a small case that ships with Fortran output and prints one PASS or FAIL per variable. FAIL is a result, not your mistake: send us the file.

**3. Run your own experiment.**

Your **case directory** is the directory your `lis.config` is written for: the one that holds it and the files it names with relative paths (parameter file, parameter table, forcing lists). It is the directory you run `LIS` from. Relative paths work in the commands below; run them from the repository root (`lisf-noahmp-jax/`).

Check first what the port can and cannot run. Shipped example, then yours:
```bash
.venv/bin/lisf-noahmp-jax-check-config -C examples/sgp_5d lis.config          # the 5-day example; last line: RESULT: OK to run
.venv/bin/lisf-noahmp-jax-check-config -C /discover/nobackup/projects/eis_freshwater/rabolafi/V5_testing/NLDAS2-v5-testing-OL lis.config.nldas2.Basic.OL   # yours: -C case dir, then the config file name
```
It lists what cannot run (errors) and which settings the port ignores.

Then run it. These four variables need full paths (the job runs from a different directory and node), so use `readlink -f` or write them out:
```bash
export R_CASE=/discover/nobackup/projects/eis_freshwater/rabolafi/V5_testing/NLDAS2-v5-testing-OL        # the case dir: holds your lis.config
export R_CFG=lis.config.nldas2.Basic.OL                                        # the name of your lis.config file
export R_REF=$R_CASE/OUTPUT_Basic_OL/netcdf                                    # your Fortran output: your lis.config's "Output directory" under the case dir; it holds SURFACEMODEL/
export DISCOVER_WORK=/discover/nobackup/$USER/noahmp_work                      # scratch for outputs (about 1,500 files per run)
sbatch -A s1234 -C rome scripts/discover/r_case_a100.sbatch                    # 4 to 6 minutes on the developer's case
```
(`R_CFG` defaults to `lis.config.nldas2.Basic.OL`, the developer's file name.) The job uses your `lis.config` with only the end date and the output directory changed (default end: 1 Dec 2008), runs, compares with your Fortran output and writes a summary. Output: `$DISCOVER_WORK/rcase/out_59492731/SURFACEMODEL/YYYYMM/LIS_HIST_*.nc`.

**4. Look at the difference.**
```bash
.venv/bin/python tools/compare/plot_diff.py $DISCOVER_WORK/rcase/diff_59492731.npz figs
```
Writes `figs_overview.png` (where and how much it differs, over time) and `figs_snapshot.png` (Fortran, JAX and their difference for one day).

**5. Change something.** Edit a copy of your `lis.config` (dates, options, parameter table), check it, then run it inside your own `sbatch` script modelled on `scripts/discover/r_case_a100.sbatch`:
```bash
cp $R_CASE/$R_CFG $R_CASE/lis.config.mytest                                                   # edit lis.config.mytest: dates, options, table
.venv/bin/lisf-noahmp-jax-check-config -C $R_CASE lis.config.mytest
.venv/bin/lisf-noahmp-jax -C $R_CASE lis.config.mytest                                        # the run itself; put this line in your sbatch script
```
What can be changed, and what happens: `docs/USER_MANUAL.md` section 4.

## What it is not

Noah-MP 5.0 with NLDAS-2 or MERRA-2 forcing, one process on one GPU. Not the rest of LIS. Seasons tested: Feb to Jul 2017, one SGP year, Oct to Nov 2008; 5.0 fluxes are compared on CONUS Feb to Apr only. The driver runs only soil configuration 1, urban 0 and irrigation off; surface runoff option 5 is not ported; data assimilation, routing and ensembles exist but are not validated against the Fortran for Noah-MP 5.0. Gate status and open items: `docs/PORT_ASSURANCE.md`.

## Layout

| Path | Purpose |
|---|---|
| `src/lisf_noahmp_jax/physics/noahmp50_jax.py` | the Noah-MP 5.0 column physics (the file to review against the Fortran) |
| `src/lisf_noahmp_jax/driver/` | LIS-style runner: config, GRIB/netCDF forcing, parameters, history output, checks |
| `examples/sgp_5d/` | self-contained case with Fortran reference output |
| `scripts/discover/` | job scripts for Discover: example, your case, speed variants, tests |
| `tools/compare/` | comparison summary and maps; `tools/replay`, `tools/lis_patches`, `tools/inventory`, `tools/mutation`: porting and audit tools |
| `tests/` | replay tests against recorded Fortran calls, example test, balance checks (`tests/README.md`) |
| `docs/` | manual, walkthrough, inventory, assurance gates, results, handoff record |

## Licence

Apache-2.0 for the project's code (`LICENSE`); the Noah-MP translation is also under the UCAR Noah-MP agreement (`licenses/UCAR-Noah-MP-LICENSE.txt`): no sale, keep `NOTICE` with every copy. Working rules for contributors and agents: `AGENTS.md`, `CONTRIBUTING.md`.
