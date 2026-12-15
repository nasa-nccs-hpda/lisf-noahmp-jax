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

## Status (end of 2026-12-15)

| # | Item | State | Evidence |
|---|---|---|---|
| 1 | ERA5 forcing (bilinear) | **Ported and compared.** SGP, 2 days: Tair, Qair (as handed to Noah-MP), LWdown, winds, PSurf, Rainf bit-identical to LIS 7.8 on 118,272 calls; SWdown 99.42% bitwise by default and 100% with `LISJAX_LIBM_TRIG=1`; the seven forcing variables in the history files are 100% bitwise | `docs/reports/ERA5_FORCING_20261215.md` |
| 2 | GDAS forcing | **Blocked.** Both LIS readers (`gdas`, `gdasT1534`) read GRIB only (`USE_GRIBAPI`); the pinned Fortran build has `#undef USE_GRIBAPI` and no ecCodes in `lisf_deps`, so there is no reference to compare with. Needs a GRIB-enabled LIS build (ecCodes) first | `lis/metforcing/gdas*/read_*.F90`, `lisf_stock/lis/make/LIS_misc.h` |
| 3 | LDT parameters for 5.0 | **Mostly done.** The 5.0 LDT configuration of the SGP case differs from the already-ported 4.0.1 one only in the output name and the model name; with the model check relaxed the Python code gives 22 of 24 variables bit-identical to LDT's file, SLOPE and ASPECT within 3.7e-7 relative (as documented earlier). Now in the package (`lisf_noahmp_jax.ldt`, `lisf-noahmp-jax-ldt`). Not ported: the optional crop, irrigation, LAI and tile-drainage files of a 5.0 setup (separate LDT runs), other landcover or soil sources, `fill` options | `docs/reports/LDT_NOAHMP5_20261215.md` |
| 4 | Other forcing readers | **Surveyed, none started.** NetCDF-only readers (no GRIB): `geos_it`, `geos5fcst`, `gddp`, `princeton`, `gswp2`, `nldas-2.0` (done), `era5` (done), `merra2` (done). Data on Discover for Princeton, NEX-GDDP-CMIP6, GSWP2 (`MET_FORCING`); no GEOS-IT archive found there. GRIB readers (GFS, NAM, ECMWF, GEFS, NARR, ...) are blocked like GDAS | survey of `lis/metforcing/*` |
| 5, 6 | Assimilation other than the soil-moisture EnKF; parameter estimation | **Blocked** (no Noah-MP 5.0 registration in LIS 7.8, so no reference) | unchanged |

Return to scope A next (instruction of 2026-12-15): the four option modules the recorded data cannot discriminate (Koren99, Green-Ampt, Smith-Parlange, sprinkler), then irrigation, EnKF reference and groundwater MMF as far as inputs allow.
