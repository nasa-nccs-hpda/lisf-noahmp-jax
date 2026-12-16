# Noah-MP 5.0 irrigation: why LIS 7.8 never irrigates (and the JAX replay mismatch)

Branch `scope-a-irrigation`. Evidence: replays of the Fortran dumps `I_irm0..3` (SGP, 8-10 Jul 2017, trigger 1, irrcrop parameter file).

## Finding
In every irrigation dump the Fortran post-state has IRWATSI/MI/FI = 0, IRNUM* = 0 and IRRSPLH = 0, although 3350 of the first 20000 records are cropland (VEGTYP 12/14) with IRFRACT 0.15-1.0 (threshold 0.1).
`IrrigationPrepare` only triggers when `FlagCropland` is true, which needs `LandUseDataName` = "USGS" or "MODIFIED_IGBP_MODIS_NOAH".
LIS 7.8 fills `Noahmp50_struc%landuse_scheme_name` (used only to read the parameter table) but never copies it to `NoahmpIO%LLANDUSE`, which the physics reads as `LandUseDataName` (`drivers/lis/ConfigVarInTransferMod.F90:78`). I found no assignment of `LLANDUSE` anywhere in `surfacemodels/land/noahmp.5.0` outside the HRLDAS driver. That the name stays blank follows from the missing assignment and from the data; I did not print it from the running binary.

## Test
`LISJAX_IRR_LIS_LANDUSE=1` makes the port treat no tile as cropland (the LIS behaviour). Replay of `I_irm1` with irrm=1 and `I_irm2` with irrm=2:
IRRSPLH max error 0 (was p99 1.5e5 W/m2), SMC p99 0 (was 1.5e-2 / 0.18), TR p99 7.5e-4 (was 2.9 / 40). Same agreement level as non-irrigation replays.
Replay tables: `lisf_discrim/replay2/`.

## Consequence
- The port's irrigation is the documented Noah-MP 5.0 physics; LIS 7.8 does not run it. Default stays physical (as for HYMAP2); the switch reproduces LIS.
- No LIS 7.8 output can validate sprinkler/micro/flood; a patched Fortran build (`LLANDUSE` set) is needed for a reference. See the follow-up section if present.
- Draft note for LIS developers (not sent): set `NoahmpIO%LLANDUSE = Noahmp50_struc(n)%landuse_scheme_name` in `NoahMP50_main.F90`.

## Follow-up: patched Fortran reference (16 Dec 2026)
`tools/fortran/irr_campaign.sh`: a copy of the hooked LIS tree with one added line in `NoahMP50_main.F90` (`NoahmpIO%LLANDUSE = trim(NoahMP50_struc(n)%landuse_scheme_name)`), built on Discover (`lisf_build_irr`). 14-day spin-up with irrigation, then 2-day hooked runs J_irm0..3 (8-10 Jul 2017, SGP). Irrigation now runs (IRRSPLH up to 2.4e7 J/m2, IRWAT* up to 0.12 m).
Replay, right option vs wrong (tables `discrimination_replay_20261216/patched_J_*`):
| dump | replayed as | IRRSPLH max | FSH max W/m2 | SMC max |
|---|---|---|---|---|
| J_irm0 (map) | 0 | 0.5 J/m2 | 3.05 | 2.9e-6 |
| J_irm0 | 1 | 1.55e5 | 171 | 0.165 |
| J_irm1 (sprinkler) | 1 | 1.0 | 3.05 | 2.9e-6 |
| J_irm1 | 2 | 1.89e5 | 212 | 1.5e-2 |
| J_irm2 (micro) | 2 | 0 | 3.05 | 2.9e-6 |
| J_irm2 | 1 | 1.55e5 | 174 | 1.5e-2 |
| J_irm3 (flood) | 3 | 0 | 3.05 | 2.9e-6 |
| J_irm3 | 2 | 0 | 3.05 | 0.182 |
All four methods are reproduced; the wrong method fails. Sprinkler P to T. Note the build differs from stock LIS 7.8 by that one line; stock LIS gives no irrigation (above).
