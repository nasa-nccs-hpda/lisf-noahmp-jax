# Scope C (framework layer): priorities and agreement tests

DRAFT, 2026-12-15, written by a Claude Code session for G. Tamkin (instruction: prioritize and port the remaining framework layer autonomously, then return to scope A). Branch `framework-c`, from the tag `v0.3.6-lis-after-handoff4`. Noah-MP 5.0 only; Discover only. No tag, nothing merged into `main`.

## Ranking
Criteria: (1) a stock Fortran reference can be run on Discover now, (2) value to Noah-MP 5.0 users, (3) effort, (4) dependencies. Evidence for each line is in the cited files.

| # | Item | Fortran reference now? | Effort | Decision |
|---|---|---|---|---|
| 1 | **ERA5 forcing** (`lis/metforcing/era5`, 1,783 lines) | Yes: the pinned stock build already compiles the ERA5 reader (objects present); data at `/discover/nobackup/projects/lis/MET_FORCING/ERA5` (monthly `FORCING_YYYYMM.nc`, 1979 to 2021, 0.25 degree land points) with `mapping.nc` and `era5_elev.nc`; a working LIS ERA5 config exists (`.../upper_colorado/010/lis.config_files/lis.config_era5`) | medium | **first** |
| 2 | **GDAS forcing** (`lis/metforcing/gdas`) | to be checked (data in `MET_FORCING/GDAS`, GRIB) | medium | second |
| 3 | **LDT parameter processing for 5.0** (`ldt/`; the earlier port `jax-port/lisjax/ldt.py` was bitwise to LDT on SGP and CONUS for older configurations) | yes (LDT is built) | large | third |
| 4 | Other forcing readers (GEOS, GFS, MSWX, AORC, ...) | per reader | medium each | only on request |
| 5 | Assimilation other than soil-moisture EnKF (55 files: LAI, snow depth, snow, TWS, USAFSI) | **no**: LIS 7.8 has no Noah-MP 5.0 registration for these observations | large | blocked, not started |
| 6 | Parameter estimation (4 files) | no practical reference | large | blocked, not started |
| 7 | Irrigation hand-off (1 file), WRF/sub-LSM coupling (6) | closed-loop irrigation is scope A; coupling is not needed offline | small / n.a. | scope A / not planned |

## Item 1: ERA5 forcing, the pre-registered agreement test
Fortran: LIS 7.8 `read_era5.F90`, `get_era5.F90`, `timeinterp_era5.F90`, the spatial interpolation `bilinear_interp(_input).F90`, `get_fieldpos.F90`, `zterp.F90`. The port must reproduce, per tile:
- the monthly file `FORCING_YYYYMM.nc` (745 hourly records, 340,819 land points), the record `(day-1)*24 + hour + 1`, the mapping `G2P` (grid cell to land point, 0 = ocean);
- Rainf = Rainf + Snowf and SWdown = DIR_SWdown + SCA_SWdown, each added in single precision after the double-to-single read; wind speed as Wind_E with Wind_N = 0;
- spatial interpolation `bilinear` (weights from `compute_grid_coord_latlon`, `get_fieldpos` with the global wrap, neighbours masked by `G2P > 0`, accepted when the weight sum is at least 0.5, single precision, the fixed summation order); `budget-bilinear` (conservative precipitation) and `neighbor` are separate steps; near-pole fixing (`polfixs`) is refused rather than approximated;
- time interpolation as the NLDAS-2 reader of the port already does (bookends at the hour, linear weights in single precision, zenith-angle interpolation of SWdown with the 0.1 rule, the 1,367 W m-2 cap, precipitation taken from the first bookend and floored at 0).

Tests, in this order, each with its threshold set before the run:
1. **Forcing level** (strict): the forcing the Fortran gives Noah-MP, recorded by the hooked build (`LIS_mp50_dump`: tair, qair, swdn, lwdn, psfc, prcp, u, v per tile and step), on the SGP domain for 2 days of ERA5 (Feb 2017), against the port's reader for the same tiles and steps. Threshold: bitwise for each variable; any difference must be explained down to the operation, as for the NLDAS-2 reader.
2. **End to end**: JAX Noah-MP 5.0 with the ERA5 reader against the Fortran history files of the same run, the same agreement table as the NLDAS-2 SGP case (p99 and max per variable; float32-level expected).
3. Unit tests with a synthetic file and mapping (bilinear weights, wrap, masked neighbours, record index at month ends), and a test that the NLDAS-2 readers are unchanged.
Out of scope for the first version, refused with a clear message: `budget-bilinear`, precipitation downscaling, elevation correction (not applied by `read_era5`), ensembles of forcing, nested domains.

## Items 2 and 3
Their tests are set when they are reached: same two-level structure (inputs against the Fortran's recorded inputs, then outputs).
