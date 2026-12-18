# What changed since the version you have (`main`, tarball v0.3.2)

Status: DRAFT 2026-12-17, for the owner's review before any delivery. Written for R, who has seen only `main`.
Branch `scope-a-irrigation` is 83 commits and 132 files (+23,181 / -382 lines) ahead of `main`. Everything below is traceable to a report in `docs/reports/` or a test in `tests/`.

## 1. Your feedback of 14 Dec: where each item stands

| Your item | Status on this branch | Where |
|---|---|---|
| Output names, `tavg`/`inst` suffixes and the `select`, `timeavg`, min/max, units and sign columns of `MODEL_OUTPUT.TBL` | **Done.** History output follows the table; 21 selected variables that were never written now are. Albedo and snow cover are fractions. | `driver/output_table.py`, `tests/test_output_table.py`, tag `v0.3.3-lis-after-handoff1` |
| Routines separated like the Fortran modules, with the Fortran names | **Partly done**: see section 2. | `docs/FORTRAN_MODULE_NAMES.md` |
| Fortran variable names inside the routines | **Not done yet**: see section 2. | |
| Land versus water-fraction pixels | **Not addressed.** You said you would investigate after AGU; nothing here depends on it. | |

## 2. Naming (your request 2)

- **Routine names: done for every routine that is one Fortran module.** About 50 routines carry the Fortran module names (`SurfaceAlbedo`, `SnowAlbedoBats`, `GroundAlbedo`, `SurfaceEnergyFluxVegetated`, `SoilWaterMain`, `NoahmpMain` and so on); the albedo, thermal, snow temperature, interception, tile drainage and soil water solver routines were split into their Fortran modules. The old names stay as aliases, so your scripts keep working. List: `docs/FORTRAN_MODULE_NAMES.md`.
- **Still one JAX routine for several Fortran modules** (listed there, with the reason): the Monin-Obukhov and Chen97 iterations for canopy top and bare ground, the BATS and TopModel surface runoff options inside `RunoffSurfaceFreeDrain`, the TopModel and equilibrium subsurface runoff inside `RunoffSubSurfaceGroundWater`, the crop modules inside `BiochemCropMain`, and the energy-balance modules inside `NoahmpMain`.
- **Variable names: done for the interface and state variables** (49 short names such as `tg`, `sneqv`, `smc` now `TemperatureGrd`, `SnowWaterEquiv`, `SoilMoisture`, each checked against the Fortran type definitions): `docs/FORTRAN_VARIABLE_NAMES.md`. Not renamed: scratch locals, names that differ per module, the upper-case dictionary keys (already the Fortran and LIS names).
- **Gate:** every rename and split was checked by replaying recorded Fortran calls (110 output arrays, three dump sets, 302,713 calls): raw bytes identical before and after.

## 3. Speed (your experiment, 61 days, 76,180 tiles, one A100)

Fortran LIS 60 ranks 1,350 s. JAX main-era code (v0.3.3 cold) 373 s, **-72.4%** against Fortran. This branch: first run with empty caches 184.9 s (**-86.3%** against Fortran); with the three optional caches filled 32.0 s (**-97.6%**), 33.3 s with history written to the file system (**-97.5%**).
The speed-up over the old JAX run (11x) exists only when the caches are filled; a first run is 2.0x. Output is byte-identical to v0.3.3 on the 10-day case of 15 Dec; on the 61-day case it is not (section 7). Source: `docs/reports/PERFORMANCE_20261215.md` (one run per row except where a count is given; node shared with other jobs).

## 4. Porting coverage (Noah-MP 5.0 only)

| | main | this branch |
|---|---|---|
| Physics modules ported and compared with Fortran (of 111) | 92 | 107 (none ported-not-compared; 4 not ported) |
| Files ported and compared (of 262) | 99 | 121 (9 ported not compared: soil-moisture assimilation) |

New evidence: option-by-option replays against Fortran with wrong-option discrimination (`OPTION_REPLAY_MATRIX_20261215.md`, `DISCRIMINATION_REPLAY_20261216.md`), a Fortran campaign for irrigation, freeze and heavy-rain cases, restart and routing evidence with caveats (`RESTART_ROUTING_EVIDENCE_20261216.md`). Not ported: groundwater MMF (runoff option 5; needs neighbouring-cell data), data assimilation with real observations.

## 5. New capabilities

- ERA5 forcing reader (bilinear, after LIS `read_era5`) with a switch that makes shortwave bit-identical to LIS on the SGP case (`ERA5_FORCING_20261215.md`).
- LDT parameter processing for Noah-MP 5.0 inside the package (`LDT_NOAHMP5_20261215.md`).
- Restart round trip in CI: a 1+1-day run equals a 2-day run, bit for bit (`tests/test_restart_roundtrip.py`).
- Optional caches and a faster output path (section 3).

## 6. Things we found in LIS 7.8 that change what "agrees with Fortran" means

None of these were reported to the LIS developers; notes are drafted, not sent.
1. **No irrigation with Noah-MP 5.0 in LIS 7.8**: `NoahmpIO%LLANDUSE` is never set, so irrigation never starts. `LISJAX_IRR_LIS_LANDUSE=1` reproduces this; with a patched Fortran the port matches irrigation methods 0 to 3 (`IRRIGATION_LIS_LANDUSE_20261216.md`).
2. **HYMAP2 runoff units**: LIS hands the router an amount per step, 900 times the rate. The port's default hands over the rate (the owner's choice, for the most accurate result); `LISJAX_HYMAP2_RUNOFF=lis-amount` reproduces LIS (`HYMAP2_NOAHMP50_20261215.md`, `LIS_DEVELOPER_NOTE_HYMAP2_RUNOFF.md`). **If you route runoff with HYMAP2, streamflow differs from your Fortran by this factor unless you set the switch.**
3. **Uninitialised variable**: `DepthYTmp` in `RunoffSurfaceDynamicVicMod.F90` (line 157) is read before it is set. The port uses 0. Two of 3,000 sampled Philip calls differ by about 3e-3; no constant depth reproduces them.

## 7. Behaviour that can change your results versus what you have

- Output file contents and names (section 1).
- HYMAP2 default (section 6, item 2).
- Irrigation: the driver still runs with irrigation off (as in main); the physics for methods 0 to 3 is ported and compared, but whether to switch it on by default is the owner's open decision.
- **Your 61-day case (1 Oct to 1 Dec 2008, 1,464 hourly files) is not byte-identical to v0.3.3.** All 1,464 files differ, in 29 variables. Against your Fortran output the two versions agree equally well: p99 of |JAX - Fortran| and the share of bit-identical values match to three digits in every variable (for example Qh p99 0.13 W/m2 on a range of 1,570; Qle 0.0145 on 735; SoilMoist 3.9e-5 on 0.96). Only the worst single cell moves, and only in a few variables (maximum |JAX - Fortran| for HEAD vs v0.3.3: Lwnet 76 vs 59 W/m2, BareSoilT 21.7 vs 16.7 K, AvgGrndT 21.5 vs 15.9 K, RadT 21.0 vs 15.5 K; SnowTProf 273 K in both, a snow layer present in one run and not the other). Those are single cells at snow or phase-change events, where a float32 rounding difference can flip a branch; the cause is not isolated to a commit. The replay of 59,136 recorded SGP calls shows the same kind of change (1 to 5 calls differ from the 14 Dec result by about one float32 step).
- The renaming of 17 Dec changed no bit: the 61-day output of the renamed code is byte-identical to the commit before it (1,464 of 1,464 files).

## 8. Verification on Discover

- Fresh install from a tarball of commit `1d3eec3` (before the renaming of 17 Dec; to be repeated on the delivery commit): environment built in 67 s; **90 tests passed** on CPU in 18 min 52 s; the 5-day example **passed** on an A100 in 44 s (one run each, 2026-12-16).
- Earlier commit `2f4d860`: 88 tests passed (988 s) and the A100 example passed in 1 min 42 s.
- 2026-12-18, commit `ccde65f` (renamed code), fresh install from a tarball in a new empty uv cache: environment built in 32 s. The A100 example test **hung** (18 min, normally 44 s): the same intermittent pipe hang as the restart test, because the test captured the CLI's output through a pipe and spawned worker processes outlived the CLI. Fixed in `91ddb92` (output to a file, timeout, process group killed); the CPU suite and the A100 example are being rerun on the fixed commit.
- 2026-12-18, 61-day compare on one A100 (`scripts/discover/rcase_compare.sbatch`), HEAD against `1d3eec3`: **1,464 of 1,464 files byte-identical**. HEAD against v0.3.3 and both against your Fortran output: section 7.
- Open: Green-Ampt and Smith-Parlange outlier call; melt-hour p99 gap.
