# ERA5 forcing: port and agreement with LIS 7.8 (branch `framework-c`, 2026-12-15)

DRAFT. Written by a Claude Code session for G. Tamkin. Scope C, item 1 (`docs/FRAMEWORK_C_PLAN.md`). Branch `framework-c` from `v0.3.6-lis-after-handoff4`; no tag, not merged.

## What is ported
`src/lisf_noahmp_jax/driver/era5.py`: the ERA5 reader of LIS 7.8 (`read_era5`, `get_era5`, `timeinterp_era5`, with `bilinear_interp(_input)`, `compute_grid_coord_latlon`, `get_fieldpos`, `zterp`) for `Met forcing sources: "ERA5"`, `Spatial interpolation method (met forcing): bilinear`, with the keys `ERA5 forcing directory:` and `ERA5 forcing tile to grid mapping file:`. Monthly files `FORCING_YYYYMM.nc` (745 hourly records of the 340,819 land points; data: `/discover/nobackup/projects/lis/MET_FORCING/ERA5`, 1979 to 2021), only the land points the tiles need are read. `check-config` accepts the source and refuses other interpolation methods.
Refused with a message: `budget-bilinear` and `neighbor`, precipitation downscaling, tiles whose bilinear weight on land points is below one half (LIS leaves them undefined), tiles within 1 degree of a pole (`polfixs`), several forcing sources, nested domains. `read_era5` applies no elevation correction and neither does the port.

## Agreement with the Fortran (SGP, 616 tiles, 1 to 3 February 2017, 15-minute step, hourly history)
Reference: LIS 7.8 (`LISF 95ae9791a`, the pinned hooked build, `docs/REFERENCE_PIN.md`) with `ERA5`, `bilinear`, run on one core of a Discover login node: 201 s for the two days, 48 history files, and the dump of every call to Noah-MP (118,272 calls).

**1. Forcing level** (`tools/compare/era5_forcing_check.py`; the port's `at()` against what the Fortran handed Noah-MP, for every tile and step; the LIS time convention of the dump needed no shift):

| Variable | values | bitwise equal | max abs difference |
|---|---|---|---|
| Tair, LWdown, Wind_E, Wind_N, PSurf, Rainf | 118,272 each | **100%** | 0 |
| Qair, as the driver converts it (qv = q/(1-q), `QV_CURR`) | 118,272 | **100%** | 0 |
| SWdown, default (double-precision trig rounded to single) | 118,272 | 99.42% | 1.2e-4 W m-2 (1.2e-6 relative) |
| SWdown, `LISJAX_LIBM_TRIG=1` (glibc `sinf`/`cosf`) | 118,272 | **100%** | 0 |

Every difference in the default SWdown is the last-bit rounding of the zenith-angle cosine (`sinf`/`cosf` of the C library against a correctly rounded value), amplified by the zenith-angle ratio; with the C library's own functions it vanishes, which was the test of this explanation.
This also exposed a difference in the **existing NLDAS-2 reader** (same `zterp` code): numpy's single-precision `sin`/`cos` made 8.8% of the shortwave values differ from LIS (SGP, 1 day: 91.22% bitwise, max relative 2.7e-6). `forcing.py` now evaluates the trig in double precision and rounds (NLDAS-2: 99.83% bitwise, max relative 2.3e-7; ERA5 99.42%), and exactly with `LISJAX_LIBM_TRIG=1`. **This changes NLDAS-2 results slightly (toward the Fortran)**; see the R's-experiment check below.

**2. End to end** (JAX Noah-MP 5.0 with the ERA5 reader against the Fortran history files, 48 hourly files, 16-CPU compute node, job 59733667):
the seven forcing variables LIS writes (`Tair_f`, `Qair_f`, `Psurf_f`, `Wind_f`, `LWdown_f`, `SWdown_f`, `Rainf_f`) are **100% bitwise equal**. Physics outputs, p99 and max of |JAX - Fortran| (range of the field): Qh 0.175 and 4.49 W m-2 (411), Qle 8.8e-3 and 0.115 (64), Qg 0.21 and 5.1 (443), Swnet 1.8e-4 and 8.3 (555), Lwnet 0.041 and 1.03 (175), SoilTemp 1.2e-3 and 0.57 K, SoilMoist 5.2e-7 and 4.3e-4 m3 m-3, SWE 1.5e-7 and 0.043 mm, VegT 4.5e-3 and 0.14 K (full table: `deliver/discover_evidence_20261130/era5_20261215/`). The default and the exact-libm runs differ by at most 0.03 points of bitwise percentage in any variable: the shortwave rounding does not matter downstream.
These sizes are those of the NLDAS-2 SGP case on its second day (`docs/reports/RESTART_CHECK_20261214.md`: Qh p99 0.30, max 6.2 W m-2), where the cause is melt-hour tiles; I did not separately examine the largest tiles of this run, so the same cause is **not shown**, only plausible. The criterion G4 of `PORT_ASSURANCE.md` (float32 noise floor) is not claimed.

## Speed (same case; hardware not matched)
Fortran 201 s (one core, login node; it reads the whole 5 GB month file twice). JAX 66 s wall on 16 CPUs of a compute node, including start-up and the first compile: 66 s against 201 s = **-67%**. One run each, with the Fortran on a shared login node.

## Tests
`tests/test_era5.py` (synthetic mapping and file: field positions with wrap and pole mirror, weights against double precision, record index, combination of the fields, time interpolation, refusals) and additions to `tests/test_forcing_speedups.py` (day-wise zenith angle equals the element-wise one; libm trig within a few ulp).

## Not shown
- Only one case: SGP, 2 days, winter. No ERA5 run on R's CONUS grid, no summer, no ocean-adjacent tiles (those are refused), no month boundary (the record index at month ends is tested on synthetic data only), no `budget-bilinear`.
- No GPU run of the ERA5 reader, and its speed on 76,180 tiles was not measured.
- Not reviewed by a LIS scientist.
