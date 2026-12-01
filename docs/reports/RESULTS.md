# Results

Numbers behind the claims in `README.md` and `docs/USER_MANUAL.md`. p99 = 99th percentile of |JAX - Fortran| over all cells and files; the maximum is reported separately because single tiles near a snow or freeze-thaw threshold behave differently (`docs/USER_MANUAL.md` section 7). One run per configuration.

## 1. The developer's experiment (Noah-MP 5.0, NLDAS-2 GRIB, CONUS 0.125 deg, 76,180 tiles)

His `lis.config.nldas2.Basic.OL` with only five lines changed (the end date, the output directory and the log path under it): 1 Oct 2008 00:00 to 1 Dec 2008 00:00, coldstart, 30-minute step, hourly history (1,464 files). Reference: his Fortran LIS 7.8 run (Intel, 60 ranks, job 59119005, 3 Nov 2026). Ours: one A100 40 GB, `scripts/discover/r_case_a100.sbatch` and `r_case_speed.sbatch`.

### Speed

| Run | Whole job step | setup | compile (first step) | model (other steps) | read forcing | write history |
|---|---|---|---|---|---|---|
| Fortran, 60 MPI ranks (his job, to the end of 30 Nov) | 22 min 30 s (1,350 s) | | | | | |
| JAX, first run, 8 reader processes, GRIB (3 runs) | 319, 327, 322 s | 16 | 121 | 14 | 121 | 37 |
| JAX, later run, 16 readers, warm compile cache, GRIB (3 runs) | 215, 218, 192 s | 4 | 15 | 14 | 104 | 46 |
| JAX, later run, warm cache, forcing converted to netCDF | 218 s | 12 | 15 | 14 | 86 | 79 |

Phase columns are from one run of each kind (the first run and the last warm-cache run; the netCDF row is its own run). The three runs of a kind differ mostly in the time to write the files (37 to 79 s with the load on the file system).

The phases do not sum to the whole step: about 10 s is Python and JAX start-up. Ratios against the Fortran job: 4.2x (first run), 6.2 to 7.0x (warm compile cache). The Fortran time is the interval between the start of his job (11:59:18) and the write time of his last 30 Nov history file (12:21:47), from file timestamps: not a timed benchmark. His job did not stop there: it kept running into 2010 (about 11.5 min per month over the whole run, 11 min per month for Oct to Nov 2008) and was cancelled at its 3-hour limit (job summary: started 11:59:18, ended 14:59:33), so Slurm's elapsed time for it (3:00:17) is not the figure to compare. `sacct` returned no record for the job; the start time and the cancellation are from `lis.59119005.out`. His run wrote hourly history, as did ours. His time includes MPI start-up and reading the parameter file; ours includes Python start-up, setup and compile. The compute share of the Fortran run was not separated. The model step (14 s for two months, 7% of the later run) is small; reading and writing files dominate. Converting the forcing to netCDF (40 s with 16 processes, 5.4 GB) did not speed up the run. The compile cache, the number of reader processes and the netCDF forcing do not change the output: the netCDF, warm-cache run is bit-identical to the first run in all 1,464 files and every variable.

CPU: 16 cores of a Discover `mil` node took 17 min 55 s for 1 Oct to 30 Nov with 3-hourly history (one run, an earlier configuration).

### Agreement (1,464 hourly files, `tools/compare/diff_summary.py`)

| Variable | range | p50 | p99 | max | identical % |
|---|---|---|---|---|---|
| Swnet (W m-2) | 985 | 0 | 3.1e-3 | 251 | 61.35 |
| Lwnet (W m-2) | 365 | 2.4e-4 | 4.3e-2 | 59.4 | 1.45 |
| Qle (W m-2) | 735 | 5.8e-4 | 1.5e-2 | 487 | 0.16 |
| Qh (W m-2) | 1570 | 1.1e-3 | 0.13 | 438 | 0.27 |
| Qg (W m-2) | 1480 | 5.5e-4 | 0.16 | 295 | 0.39 |
| Evap (kg m-2 s-1) | 2.9e-4 | 2.3e-10 | 5.5e-9 | 1.9e-4 | 0.15 |
| SWE (mm) | 609 | 0 | 1.7e-3 | 6.57 | 82.11 |
| SnowDepth (m) | 2.16 | 0 | 1.4e-5 | 3.3e-2 | 82.03 |
| SoilMoist (m3 m-3, layers pooled) | 0.962 | 1.0e-5 | 3.9e-5 | 4.2e-2 | 1.47 |
| SoilTemp (K, layers pooled) | 64.5 | 3.1e-5 | 6.1e-3 | 9.61 | 27.46 |
| Snowcover | 1 | 0 | 6.9e-5 | 1.0 | 86.04 |
| Tair, Qair, Psurf, SWdown, LWdown (forcing) | | 0 | 0 | 0 | 100 |
| Wind speed (forcing) | 23.6 | 0 | 9.7e-7 | 1.9e-6 | 83.29 |

Rare large differences, of 111.5 million tile-hours per variable: latent heat above 50 W m-2: 488 (0.00044%); sensible heat: 608; ground heat: 331; net shortwave: 71; SWE above 1 mm: 3,352 (0.003%). One greenness value differs by more than 0.01 (maximum 0.58): not examined.

Figures: `docs/figures/rcase_overview.png` (largest difference per tile, p99 and worst tile over time, distribution) and `docs/figures/rcase_snapshot.png` (Fortran, JAX and difference on 30 Nov 12:00).

## 2. Our own CONUS case (Noah-MP 5.0, 60 days, Feb to Apr 2017, 15-minute step, 6-hourly history, 0.125 deg)

Baselines are our own Fortran builds (GNU 14.2), not the developer's.

| | Result |
|---|---|
| Agreement | p99 SWE 0.023 mm, soil temperature 0.021 K, soil moisture 1e-4; fluxes p99 Qle 0.04, Qh 0.49, Qg 0.63 W m-2 against limits 5, 10, 5 fixed beforehand |
| Largest flux differences | 650 of 18 million tile-hours over 50 W m-2, all on thin near-freezing snow; replayed from the Fortran state they match to 0.002 W m-2; a 3e-5 K input nudge or float64 gives the same drift |
| Balance checks | NaN, range, energy and water-balance residuals no worse than the Fortran's (`driver/sanity.py`, `tests/test_sanity_g5.py`) |
| Speed, one V100 | 255 s: 172x one Fortran core (43,900 s); 12.1x 20-core MPI (3,092 s, output identical); 8.7x 40-core MPI (2,207 s, but that Fortran run has wrong output in 2.7% of tiles, a fault in our GNU build, not isolated) |

## 3. Open item: the GNU MPI fault

Our GNU-built LIS 7.8 gives different output on 32 or more ranks than on 20. The developer's Intel build is bitwise identical at 20, 32 and 40 ranks (`intel_xcheck_20261110.md`). Likely our build or patches; not isolated.

## Evidence files

| File | Contents |
|---|---|
| `discover_r_case_60d_20261110.md` | first runs of the developer's experiment (CPU and A100) |
| `flux_compare_mp5_60d_20261110.md`, `flux_outliers_mp5_60d_20261111.md` | flux agreement and the outlier tiles on the CONUS case |
| `cmp_mpi20_vs_serial_60d_20261104.txt` | the 20-rank against serial comparison |
| `intel_xcheck_20261110.md` | the Intel build at 20, 32 and 40 ranks |
| `ENVIRONMENT.md` | software versions of the runs |
