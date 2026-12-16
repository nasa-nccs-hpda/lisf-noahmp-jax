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
