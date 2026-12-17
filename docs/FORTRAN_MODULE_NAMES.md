# Routine names against the Fortran modules (R's request of 2026-12-14)

R asked that `physics/noahmp50_jax.py` keep the routines separated as the Fortran Noah-MP 5.0 modules are, with the Fortran names, and keep the Fortran
variable names. This file records how far that has gone. Work of 2026-12-14 to 17 on branch `scope-a-irrigation`; not in a tagged release yet.

**The rule for every change:** no number may change. Gate: the replay of recorded Fortran calls (`tools/replay/save_replay_outputs.py`: 59,136 default-option SGP calls,
184,441 CONUS calls with the CLASS snow albedo and snow, 59,136 July SGP calls with dynamic vegetation; 110 output arrays each) must give the same raw bytes before and after,
plus `tests/test_fortran_modules.py` (the new chain against the frozen old routine on random inputs).

## Verification on Discover (2026-12-15)

Commit `5474cf9` (tarball sha256 `c02c3d9556f5f559174258804845fd13f93855e815f8edf838dfb05da19dc9da`, made with `git archive`): the example **PASS** on an A100 (job 59721902, 1:35) and **63 tests passed** on CPU
(job 59721903, 10:35; v0.3.3: 50 passed in 10:27, +1.3%). The environment was the one of the verified v0.3.3 candidate (same `uv.lock`; the source of the tarball ran on it through `PYTHONPATH`), not a
fresh install, because of the file quota. The later commit `f721a43` adds only aliases and this document. R's experiment was not rerun on this branch; the bit-for-bit replay gate (59,136 + 184,441 + 59,136
recorded Fortran calls, 110 output arrays each) is the evidence for the physics.

## Done: split into the Fortran modules

| Fortran module | JAX routine | Old name |
|---|---|---|
| SnowAgingBatsMod | `SnowAgingBats` | inside `albedo` |
| SnowAlbedoBatsMod | `SnowAlbedoBats` | inside `albedo` |
| SnowAlbedoClassMod | `SnowAlbedoClass` | inside `albedo` |
| GroundAlbedoMod | `GroundAlbedo` | inside `albedo` |
| SurfaceAlbedoMod | `SurfaceAlbedo` | `albedo` |
| SnowThermalPropertyMod | `SnowThermalProperty` | inside `thermoprop` |
| SoilThermalPropertyMod | `SoilThermalProperty` | inside `thermoprop` |
| GroundThermalPropertyMod | `GroundThermalProperty` | `thermoprop` |
| SoilSnowThermalDiffusionMod | `SoilSnowThermalDiffusion` | inside `tsnosoi` |
| SoilSnowTemperatureSolverMod | `SoilSnowTemperatureSolver` | inside `tsnosoi` |
| SoilSnowTemperatureMainMod | `SoilSnowTemperatureMain` | `tsnosoi` |
| CanopyWaterInterceptMod | `CanopyWaterIntercept` | inside `precip_heat` |
| PrecipitationHeatAdvectMod | `PrecipitationHeatAdvect` | inside `precip_heat` (`precip_heat` stays as the function that calls both and forms the totals the driver uses) |

## Done: renamed (the JAX routine is exactly one Fortran module)

`VaporPressureSaturation` (esat), `HumiditySaturation` (calhum), `AtmosForcing` (atm), `PhenologyMain` (phenology), `CanopyHydrology` (canwater),
`CanopyRadiationTwoStream` (twostream), `SurfaceRadiation` (radiation), `ResistanceLeafToGround` (ragrb), `ResistanceCanopyStomataJarvis` (canres),
`ResistanceCanopyStomataBallBerry` (stomata), `MatrixSolverTriDiagonal` (rosr12), `SoilSnowWaterPhaseChange` (phasechange), `SnowLayerWaterCombo` (combo),
`SnowLayerCombine` (combine), `SnowLayerDivide` (divide), `SnowpackCompaction` (compact), `SnowfallBelowCanopy` (snowfall), `SnowpackHydrology` (snowh2o),
`SnowWaterMain` (snowwater), `RunoffSurfaceVic` (runoff_vic), `RunoffSurfaceXinAnJiang` (runoff_xaj), `IrrigationSprinkler`, `IrrigationMicro`, `IrrigationFlood`
(irrigation_*), `TileDrainageEquiDepth` (tile_equi_depth), `WaterMain` (water), `SoilWaterSupercoolKoren99` (frh2o_mp), `SoilWaterInfilPhilip` (philip_infil; also
`IrrigationInfilPhilip`). The old names are aliases at the end of the file; tools and tests that use them keep working.

## Shared routines (one JAX routine for two Fortran modules; not split on purpose)

`sfcdif1` is the Monin-Obukhov iteration of both `ResistanceAboveCanopyMostMod` and `ResistanceBareGroundMostMod`; `sfcdif2` is the Chen97 iteration of `ResistanceAboveCanopyChen97Mod` and
`ResistanceBareGroundChen97Mod`. The port calls each once for the canopy-top case and once for the bare-ground case with that case's roughness and displacement, and both were compared with
the Fortran. Both Fortran names point at the one routine (`ResistanceAboveCanopyMost = ResistanceBareGroundMost = sfcdif1`; `ResistanceAboveCanopyChen97 = ResistanceBareGroundChen97 = sfcdif2`).
Whether the Fortran's two copies are exactly the same computation was not checked line by line.

## Corrections to `PORT_INVENTORY.md` found while splitting

- `canwater` is `CanopyHydrologyMod` alone; the inventory also lists `CanopyWaterInterceptMod` under it. The interception was inside `precip_heat`, which is why that routine is now two
  (`CanopyWaterIntercept`, `PrecipitationHeatAdvect`). A first version of this change named the combined routine `PrecipitationHeatAdvect` as if it were one module; that was wrong and is fixed.
- `tools/inventory/port_inventory.py` mapped JAX names to modules by the old names. It now resolves the aliases and maps the split modules to their own routines; its counts are unchanged (T 92, P 15, N 4, D 15) and it reports no unmapped name. `docs/PORT_INVENTORY.md` itself has not been regenerated.

## Done on 2026-12-17: the remaining routines

Renamed (the routine is one Fortran module; the old name is an alias): `vege_flux` is `SurfaceEnergyFluxVegetated`, `bare_flux` is `SurfaceEnergyFluxBareGround`, `infil` is `RunoffSurfaceFreeDrain`,
`zwteq` is `WaterTableEquilibrium`, `runoff_dvic` is `RunoffSurfaceDynamicVic`, `irrigation_prepare` is `IrrigationPrepare`, `groundwater` is `RunoffSubSurfaceGroundWater`, `carbon_nature` is `BiochemNatureVegMain`,
`carbon_crop` is `BiochemCropMain`, `soilwater` is `SoilWaterMain`, `sflx_mp` is `NoahmpMain`. Correction to the "Not done" list of 2026-12-15: `vege_flux` and `bare_flux` each are one Fortran module (the leaf-to-ground and stomata resistances were already separate routines).
Split: `tile_drainage` into `TileDrainageSimple` and `TileDrainageHooghoudt` (`tile_drainage` stays as the dispatcher); the soil water solve inside `SoilWaterMain` into `SoilWaterDiffusionRichards` (fluxes and tridiagonal coefficients) and `SoilMoistureSolver` (the solve and the redistribution of water above porosity).
Variables: the interface and state variables now carry the Fortran long names, see `FORTRAN_VARIABLE_NAMES.md`.
Gate: replay of the recorded Fortran calls (110 arrays x 3 dump sets), raw bytes identical to the code before the change. Note: on this commit the three replay sets differ from the 2026-12-14 clean baselines in 1 to 5 calls of 59,136 (at most about 1e-7 of the range, one float32 step; cause not isolated), so the gate used a baseline made from the commit before the renaming.

## Still shared (several Fortran modules in one JAX routine; not split)

- `sfcdif1`, `sfcdif2` (canopy-top and bare-ground cases of Monin-Obukhov and Chen97), as above.
- `RunoffSurfaceFreeDrain` also serves the BATS and TopModel surface runoff options (the Fortran modules `RunoffSurfaceBats`, `RunoffSurfaceTopModelEqui`, `RunoffSurfaceTopModelGrd`); `RunoffSubSurfaceGroundWater` also stands for the TopModel groundwater and the equilibrium and drainage subsurface runoff modules; `IrrigationPrepare` includes `IrrigationTrigger`; `BiochemCropMain` includes `CropGrowDegreeDay` and the crop carbon flux; `NoahmpMain` includes `EnergyMain`, `SurfaceEmissivity`, `GroundRoughnessProperty`, `PsychrometricVariable`, `SnowCoverGroundNiu07`, `SoilWaterTranspiration` and the energy-balance orchestration. `inventory` lists each Fortran module with the routine that holds it.

## Not done

- Splitting the shared routines above into one JAX routine per Fortran module (it changes the structure of `NoahmpMain` the most; the gate would cover it, but it is not done).
- Fortran names for scratch locals and for the short names listed under "not renamed" in `FORTRAN_VARIABLE_NAMES.md`.
- Constants: the JAX routines hard-code some values the Fortran reads from `NoahmpTable.TBL` (for example 0.95 and 0.65 in `SnowAlbedoBats`: FreshSnoAlbVisBats and FreshSnoAlbNirBats).
  They are equal for the shipped table; a different table changes the Fortran and not the port for these constants. Not changed here (it would change numbers by design).
- The glacier routines (`noahmp50_glacier_jax.py`) still call the old names (aliases) and the short variable names.
