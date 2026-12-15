# Routine names against the Fortran modules (R's request of 2026-12-14)

R asked that `physics/noahmp50_jax.py` keep the routines separated as the Fortran Noah-MP 5.0 modules are, with the Fortran names, and keep the Fortran
variable names. This file records how far that has gone. Branch `fortran-modules`; not in a tagged release yet.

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

## Not done

- Routines that stand for several Fortran modules and have not been split: `vege_flux`,
  `bare_flux` (ResistanceGroundEvaporation, SurfaceEnergyFluxVegetated/BareGround), `infil` (RunoffSurfaceBats, TopModelEqui, TopModelGrd, FreeDrain: the code is the FreeDrain one), `zwteq`, `runoff_dvic`, `soilwater`, `groundwater`,
  `tile_drainage`, `irrigation_prepare`, `carbon_nature`, `carbon_crop`, and the top-level `sflx_mp` (eight modules).
- Fortran variable names. The routines use the short names of the older monolithic Noah-MP (`tg`, `tv`, `fsno`, `sneqv`); the 5.0 modules use long names (`TemperatureGrd`,
  `SnowWaterEquiv`). The docstrings of the split routines give the correspondence for their arguments; the renaming itself is not done.
- Constants: the JAX routines hard-code some values the Fortran reads from `NoahmpTable.TBL` (for example 0.95 and 0.65 in `SnowAlbedoBats`: FreshSnoAlbVisBats and FreshSnoAlbNirBats).
  They are equal for the shipped table; a different table changes the Fortran and not the port for these constants. Not changed here (it would change numbers by design).
- The glacier routines (`noahmp50_glacier_jax.py`) still call the old names (aliases).
