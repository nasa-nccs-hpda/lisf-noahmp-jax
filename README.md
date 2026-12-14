# lisf-noahmp-jax

Noah-MP 5.0, as NASA's Land Information System (LIS 7.8) runs it, rewritten in JAX so it runs on a GPU, and checked against the real Fortran LIS. It reads the `lis.config`, parameter file, parameter table and NLDAS-2 forcing you already use and writes LIS-style history files. A research prototype by one person with an AI assistant; nobody who knows LIS or Noah-MP has reviewed the physics yet.

## In one minute

On the LIS developer's own NLDAS-2 experiment (76,180 tiles, 1 Oct to 1 Dec 2008, his `lis.config` with only the end date and the output paths changed, 30-minute step, hourly history), against his 60-rank Fortran job over the same two months (22 min 30 s; his job went on to 2010 and ended at its 3-hour limit):

| | Result |
|---|---|
| Speed, one A100 | **3 min 12 s to 3 min 38 s** on later runs (compile cache on; three runs), **5 min 19 s to 5 min 27 s** on the first run (three runs): **6 to 7x** and **4.2x** the Fortran. The model step itself is 14 s; the rest is reading and writing files. |
| Agreement | weather input bit-identical; typical tile at float32 rounding level (p99: snow water equivalent 0.0017 mm, soil temperature 0.0061 K, latent heat 0.015 W/m2); rare worst tiles larger (6.6 mm, 9.6 K), in the northern snow zone |
| Coverage | everything his run uses is ported and tested; what else is ported is listed file by file in `docs/PORT_INVENTORY.md` |

Three runs of each kind; one Fortran run; the Fortran time is read from the write times of his history files, not a timed benchmark; his run wrote hourly history and so did ours. Details, caveats and the maps: `docs/USER_MANUAL.md` sections 6 and 7, `docs/reports/RESULTS.md`.

## Where to look

| You want | Read |
|---|---|
| to run it, in order | below |
| the five-minute slide deck (to review; not needed to run the software) | `docs/slides/noahmp_jax_handoff.pdf` |
| what each setting does, what you can change, what to expect, what to do when your experiment needs something not ported, how to use an AI agent | `docs/USER_MANUAL.md` |
| what is ported, file by file | `docs/PORT_INVENTORY.md` |
| numbers and evidence | `docs/reports/RESULTS.md` |
| what is not decided (maintainer, acceptance, support) | `docs/handoff.md` |

## Run it (Discover)

Compute nodes cannot reach PyPI, so the environment is built on a login node; runs go to compute nodes with `sbatch`. Everything below is filled in for the developer's case. Only two values cannot be known in advance, and they are the only `<X>` in the commands:

- `<account>`: your Slurm account (not your username). List yours with `sacctmgr -nP show assoc user=$USER format=account,partition | grep gpu_a100` (A100 jobs) or `... | grep compute` (CPU jobs); use the first column, for example `s1234`. No A100 access: use the CPU scripts.
- `<jobid>`: the number `sbatch` prints (`Submitted batch job 59490664`).

**1. Build the environment (login node, about 5 minutes).**

First check your disk space. The install writes about 5.5 GB and 34,000 files under `/discover/nobackup/$USER`, and each run of step 3 writes about 1,500 more files. Discover limits both the size and the number of files:
```bash
showquota        # the nobackup row (dnb...): "files" must be at least 40,000 below its "limit" and "KB" at least 6 GB below its "limit". The home row (dhome) should not grow: the install is kept out of it.
```
If either is short, free space first (see below). Then:
```bash
module load python/GEOSpyD/24.11.3-0/3.12
mkdir -p /discover/nobackup/$USER/noahmp && cd /discover/nobackup/$USER/noahmp   # not /tmp or your home: several GB
cp /panfs/ccds02/nobackup/people/gtamkin/share_testers/lisf-noahmp-jax-*.tar.gz .   # or copy it from where you received it
sha256sum lisf-noahmp-jax-*.tar.gz             # must equal the checksum in the email or message; if not, stop
tar xzf lisf-noahmp-jax-*.tar.gz && cd lisf-noahmp-jax
export UV_CACHE_DIR=/discover/nobackup/$USER/noahmp/uv_cache      # downloads are several GB: keep them out of your home directory (its quota is small)
python3 -m venv ../uvboot && ../uvboot/bin/pip install -q uv==0.13.7 && ../uvboot/bin/uv sync --locked --extra test --extra gpu --extra grib --extra plot
```
`module load` must come first: the environment needs its Python 3.12 (`python3 --version` should say 3.12). The `UV_CACHE_DIR` line keeps the package downloads (5.4 GB) in nobackup, because the home directory's quota is small.

**If a command stops with `Disk quota exceeded`:** the error names the path it was writing. Under `/home/...` (for example `~/.cache/uv`): the `UV_CACHE_DIR` line did not run in this shell; clear the home caches and rerun it. Under `/discover/nobackup/...`: nobackup is full, by size or by number of files; `showquota` shows which. Free space, delete the half-built `.venv`, and run the `uv sync` line again:
```bash
rm -rf ~/.cache/uv ~/.cache/pip                      # caches only: safe, they are downloaded again when needed
rm -rf /discover/nobackup/$USER/noahmp/lisf-noahmp-jax/.venv     # the half-built environment
rm -rf <an old directory of yours>                   # only what you know you no longer need; many small files (builds, old runs) count most: find <dir> | wc -l
export UV_CACHE_DIR=/discover/nobackup/$USER/noahmp/uv_cache
cd /discover/nobackup/$USER/noahmp/lisf-noahmp-jax && ../uvboot/bin/uv sync --locked --extra test --extra gpu --extra grib --extra plot
```

**2. Check the install: the 5-day example (batch job, 2 to 5 minutes including the wait in the queue).**
```bash
sbatch -A <account> -C rome scripts/discover/example_a100.sbatch   # one A100. CPU: scripts/discover/example_cpu.sbatch
tail -F example_a100_<jobid>.out                                  # follow the log as it is written (Ctrl-C to stop); last line: RESULT: PASS
```
It runs a small case that ships with Fortran output and prints one PASS or FAIL per variable. FAIL is a result, not your mistake: send us the file.

**3. Run your experiment (the default job, about 18 minutes: the run itself takes 4 to 6, comparing 1,464 files takes the rest).**

Set four variables, then submit. They need full paths (the job runs on another node). The values below are the developer's; replace them for another case.
```bash
export R_CASE=/discover/nobackup/projects/eis_freshwater/rabolafi/V5_testing/NLDAS2-v5-testing-OL   # the directory that holds your lis.config
export R_CFG=lis.config.nldas2.Basic.OL                    # your lis.config file's name in that directory
export R_REF=$R_CASE/OUTPUT_Basic_OL/netcdf                # your Fortran history directory (has SURFACEMODEL/ in it): your config's "Output directory" line, under $R_CASE
export DISCOVER_WORK=/discover/nobackup/$USER/noahmp_work  # scratch for our output: about 1,500 files per run; delete runs you are done with: rm -rf $DISCOVER_WORK/rcase/out_<jobid>

.venv/bin/lisf-noahmp-jax-check-config -C $R_CASE $R_CFG   # optional: says what cannot run; last line: RESULT: OK to run
sbatch -A <account> -C rome scripts/discover/r_case_a100.sbatch
```
`sbatch` prints `Submitted batch job <jobid>`. Follow the job as it runs with `tail -F rcase_a100_<jobid>.out` (in the directory you submitted from; Ctrl-C to stop; the file appears when the job starts). When the job ends, read it. You should see `history files written: 1464` and a table comparing our output with your Fortran output, one row per variable. Our history files are in `$DISCOVER_WORK/rcase/out_<jobid>/SURFACEMODEL/`.

The job runs your `lis.config` as it is, from its start date (1 Oct 2008) to 1 Dec 2008: the two months we timed and compared. Your own file ends 1 Oct 2010, which would be 24 months, so the job shortens the end date; set `END_Y`, `END_M`, `END_D` for a different end. It does this on a copy of the file with five lines changed, so your file is untouched: the ending year, month and day, and the `Output directory` and `Diagnostic output file` (they point into `$DISCOVER_WORK` so nothing is written into your Fortran output).

**4. Look at the difference.** Draw where and how much the port differs from your Fortran output, for the job of step 3 (`<jobid>` is its number):
```bash
.venv/bin/python tools/compare/plot_diff.py $DISCOVER_WORK/rcase/diff_<jobid>.npz figs
```
It writes `figs_overview.png` (where and how much, over time) and `figs_snapshot.png` (Fortran, port and difference for one day: 30 Nov 2008 12:00).

To view them, copy them to your own computer and open them there (the files are in the directory you ran the command from; `pwd` there shows the full path). From a terminal on your computer:
```bash
scp discover:<full path>/figs_*.png .     # "discover" = the host you ssh to in step 1; or use sftp the way you log in
```
In VS Code connected to Discover, clicking a `.png` in the file explorer opens it. `display figs_overview.png` works only if your X forwarding does (it did not work for one tester).

**5. Change the configuration and rerun (optional).**

Copy your `lis.config`, edit the copy, check it, and run the same job on it by changing `R_CFG`:
```bash
mkdir -p $DISCOVER_WORK && cp $R_CASE/$R_CFG $DISCOVER_WORK/lis.config.mytest   # a copy in your scratch; any name you like (your case directory stays untouched)
# edit $DISCOVER_WORK/lis.config.mytest: an option, the parameter table, a model setting, ...
.venv/bin/lisf-noahmp-jax-check-config -C $R_CASE $DISCOVER_WORK/lis.config.mytest    # must end: RESULT: OK to run
export R_CFG=$DISCOVER_WORK/lis.config.mytest            # a full path is used as given; a bare name is looked for in $R_CASE
sbatch -A <account> -C rome scripts/discover/r_case_a100.sbatch
```
- **Dates:** do not edit the ending date in the copy; the job overwrites it. Set it before `sbatch`, for example to stop on 15 Oct: `export END_Y=2008 END_M=10 END_D=15`. The start date is read from your file. Your Fortran output has to cover the period you choose, because the job compares against it.
- **Tiling:** the port runs one tile per grid cell, so the `Minimum cutoff percentage` lines change nothing; the check-config step says so. A different tiling means a new LDT parameter file.
- **Anything else the checker does not flag** in `lis.config` is used as you wrote it. `docs/USER_MANUAL.md` section 4 says, setting by setting, what can be changed and what happens.
- To run only the port, with no comparison, use `.venv/bin/lisf-noahmp-jax -C $R_CASE $DISCOVER_WORK/lis.config.mytest` inside your own `sbatch` script modelled on `scripts/discover/r_case_a100.sbatch`.

**6. Look at the difference for the changed run (optional).** The same command with the new job's number. The snapshot hour must fall inside your period, so set it before `sbatch` in step 5 if you shortened the run: `export SNAP=YYYYMMDDHH` (default 2008113012).
```bash
.venv/bin/python tools/compare/plot_diff.py $DISCOVER_WORK/rcase/diff_<new jobid>.npz figs_mytest
```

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
| `docs/` | manual, inventory, assurance gates, results, handoff record |

## Licence

Apache-2.0 for the project's code (`LICENSE`); the Noah-MP translation is also under the UCAR Noah-MP agreement (`licenses/UCAR-Noah-MP-LICENSE.txt`): no sale, keep `NOTICE` with every copy. Working rules for contributors and agents: `AGENTS.md`, `CONTRIBUTING.md`.
