# Fortran variable names in the JAX routines

R asked (2026-12-14) that the variable names follow the Fortran. Done on 2026-12-17: the **interface and state variables** (arguments and the locals that carry them) of the routines named after Fortran modules now use the Noah-MP 5.0 long names. Every name below was checked against the Fortran type definitions (`EnergyVarType`, `WaterVarType`, `ForcingVarType`, `ConfigVarType`; the file is the third column).
Gate: the replay of recorded Fortran calls gives the same raw bytes before and after (110 arrays, three dump sets), and the test suite passes. No number changed.

## What is renamed

| Old (short, from the monolithic Noah-MP) | Fortran name | Declared in | Meaning in the Fortran |
|---|---|---|---|
| `sfctmp` | `TemperatureAirRefHeight` | Forcing | Air temperature [K] forcing at reference height |
| `sfcprs` | `PressureAirRefHeight` | Forcing | air pressure [Pa] at reference height |
| `rhoair` | `DensityAirRefHeight` | Energy | density air [kg/m3] at reference height |
| `qair` | `SpecHumidityRefHeight` | Forcing | Specific humidity [kg water vapor / kg moist air] forcing at reference height |
| `uu` | `WindEastwardRefHeight` | Forcing | wind speed [m/s] in eastward dir at reference height |
| `vv` | `WindNorthwardRefHeight` | Forcing | wind speed [m/s] in northward dir at reference height |
| `zlvl` | `RefHeightAboveGrd` | Energy | reference height [m] above ground |
| `lwdn` | `RadLwDownRefHeight` | Forcing | downward longwave radiation [W/m2] at reference height |
| `cosz` | `CosSolarZenithAngle` | Config | cosine solar zenith angle |
| `dt` | `MainTimeStep` | Config | noahmp main timestep [sec] |
| `tg` | `TemperatureGrd` | Energy | ground temperature [K] |
| `tv` | `TemperatureCanopy` | Energy | vegetation/canopy temperature [K] |
| `tah` | `TemperatureCanopyAir` | Energy | canopy air temperature [K] |
| `eah` | `PressureVaporCanAir` | Energy | canopy air vapor pressure [Pa] |
| `fveg` | `VegFrac` | Energy | greeness vegetation fraction |
| `elai` | `LeafAreaIndEff` | Energy | effective leaf area index, after burying by snow |
| `esai` | `StemAreaIndEff` | Energy | effective stem area index, after burying by snow |
| `lai` | `LeafAreaIndex` | Energy | leaf area index |
| `sai` | `StemAreaIndex` | Energy | stem area index |
| `fwet` | `CanopyWetFrac` | Water | wetted or snowed fraction of the canopy |
| `fsno` | `SnowCoverFrac` | Water | snow cover fraction |
| `zpd` | `ZeroPlaneDispSfc` | Energy | surface zero plane displacement [m] |
| `z0m` | `RoughLenMomSfc` | Energy | roughness length, momentum, surface [m] |
| `hcan` | `HeightCanopyTop` | Energy | height of canopy top [m] |
| `emg` | `EmissivityGrd` | Energy | ground emissivity |
| `emv` | `EmissivityVeg` | Energy | vegetation emissivity |
| `albgrd` | `AlbedoGrdDir` | Energy | ground albedo (direct beam: vis, nir) |
| `albgri` | `AlbedoGrdDif` | Energy | ground albedo (diffuse: vis, nir) |
| `albsnd` | `AlbedoSnowDir` | Energy | snow albedo for direct(1=vis, 2=nir) |
| `albsni` | `AlbedoSnowDif` | Energy | snow albedo for diffuse(1=vis, 2=nir) |
| `smc` | `SoilMoisture` | Water | total soil moisture [m3/m3] |
| `sh2o` | `SoilLiqWater` | Water | soil liquid moisture [m3/m3] |
| `sice` | `SoilIce` | Water | soil ice moisture [m3/m3] |
| `snowh` | `SnowDepth` | Water | snow depth [m] |
| `sneqv` | `SnowWaterEquiv` | Water | snow water equivalent (ice+liquid) [mm] |
| `sneqvo` | `SnowWaterEquivPrev` | Water | snow water equivalent at previous time step (mm) |
| `snice` | `SnowIce` | Water | snow layer ice [mm] |
| `snliq` | `SnowLiqWater` | Water | snow layer liquid water [mm] |
| `isnow` | `NumSnowLayerNeg` | Config | actual number of snow layers (negative) |
| `canliq` | `CanopyLiqWater` | Water | intercepted canopy liquid water [mm] |
| `canice` | `CanopyIce` | Water | intercepted canopy ice [mm] |
| `zwt` | `WaterTableDepth` | Water | water table depth [m] |
| `qsnow` | `SnowfallGround` | Water | snowfall on the ground (below canopy) [mm/s] |
| `qrain` | `RainfallGround` | Water | ground surface rain rate [mm/s] |
| `zsoil` | `DepthSoilLayer` | Config | depth [m] of layer-bottom from soil surface |
| `dzsnso` | `ThicknessSnowSoilLayer` | Config | snow and soil layer thickness [m] |
| `stc` | `TemperatureSoilSnow` | Energy | snow and soil layer temperature [K] |
| `fp` | `PrecipAreaFrac` | Water | fraction of the gridcell that receives precipitation |
| `tbot` | `TemperatureSoilBottom` | Forcing | bottom boundary condition for soil temperature [K] |

The rename covers 53 routines of `physics/noahmp50_jax.py`. A routine is skipped for a name when the Fortran name already exists in it. These helpers keep their short names because their arguments are scalars of one layer or generic: `tdfcnd`, `tdc`, `at`, `sel_write`, `VaporPressureSaturation`, `HumiditySaturation`, `SoilWaterSupercoolKoren99`, `fpice_wetbulb` and the underscore helpers.

## What is not renamed (and why)

- **Scratch locals** with no counterpart in the Fortran (loop temporaries such as `temp1`, `wt1`, `xs`) and locals the Fortran names differently in each module. The Fortran modules use their own local names; matching them one by one was not attempted.
- **Layer and flux variables** where one short name stands for several Fortran names depending on the routine (`dz`, `t`, `rain`, `snow`, `pah*`, `qin*`, `ts`, `h`). They keep the short name; the docstring of each routine says what it is.
- **Dictionary keys** in the replay and output interfaces (`P["SMCMAX"]`, `x["DT"]`, output names such as `FSA`): these already are the upper-case names of the Fortran dump and LIS output, and tools read them.
- **Parameter names** in the table dictionary `P`: they already follow `NoahmpTable.TBL`.
- **Glacier routines** (`noahmp50_glacier_jax.py`): not touched.
- Keyword arguments (`pet=`, `gla=`, `tksno=`, `td=`) are unchanged.
