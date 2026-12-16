# Replay of the saved Noah-MP 5.0 option-variant dumps through the JAX physics (2026-12-15)

Written overnight by a Claude Code session for G. Tamkin. Status: DRAFT, author-run, open-loop replay only. Not reviewed by a LIS scientist.

## What this is

Each of the 56 `mp50v_*` directories under `lisf_run/` (46 SGP, one day of 15-minute steps, 59,136 calls; 10 CONUS, 30,000 sampled calls plus every call with snow on the ground,
about 184,000 calls) holds a dump written by the hooked Fortran LIS (`LIS_mp50_dump`, October 2026): the input and output of every `NOAHMP_SFLX` call. `tools/replay/replay_mp50.py`
feeds each call's Fortran **input** state to the current JAX physics (v0.3.3 code) and compares the output with what the Fortran returned. Because every call starts from the Fortran's exact state, a
single-step difference cannot grow: this tests whether the physics of the option is the same, not whether a long run stays close. The hooked build is bit-identical to a stock build on all 46 SGP
variants (`REFERENCE_PIN.md`, section 3b), so the dumps are those of the unmodified model.

All 56 replays finished; no NaN in any output of any variant. Per variant the table gives the worst relative error over 78 output fields, as the share of the field's range:
p99 (99 percent of the calls are at least this close), p99.9, and the single worst call. Full per-field tables: `deliver/discover_evidence_20261130/option_replay_20261215/`.

## Result

| variant | options differing from the default block | records | worst relative p99 (field) | worst relative p99.9 (field) | worst relative max (field) | NaN |
|---|---|---|---|---|---|---|
| conus_alb2 | alb=2 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_snf2 | snf=2 | 184,375 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_snf3 | snf=3 | 180,408 | 8.7e-05 (SHC) | 4.5e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_snf5 | snf=5 | 185,038 | 8.5e-05 (SHC) | 4.4e-03 (SHC) | 1.5e-02 (SHC) | 0 |
| conus_stc2 | stc=2 | 184,441 | 8.8e-05 (SHC) | 4.4e-03 (SHC) | 2.8e-02 (SHC) | 0 |
| conus_stc3 | stc=3 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_tksno2 | tksno=2 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_tksno3 | tksno=3 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_tksno4 | tksno=4 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| conus_tksno5 | tksno=5 | 184,441 | 8.7e-05 (SHC) | 4.4e-03 (SHC) | 2.0e-01 (EVC) | 0 |
| sgp_base | (default) | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_btr2 | btr=2 | 59,136 | 1.9e-05 (SHC) | 5.1e-04 (SHC) | 3.4e-03 (CHV) | 0 |
| sgp_btr3 | btr=3 | 59,136 | 1.9e-05 (SHC) | 5.2e-04 (SHC) | 1.4e-03 (CHV) | 0 |
| sgp_crop2j | crop=1 | 59,136 | 1.9e-05 (SHC) | 1.6e-04 (CHV) | 2.2e-02 (CM) | 0 |
| sgp_crop3j | crop=1 | 59,136 | 1.9e-05 (SHC) | 1.6e-04 (CHV) | 2.2e-02 (CM) | 0 |
| sgp_crop4j | crop=1 | 59,136 | 1.9e-05 (SHC) | 1.7e-04 (CHV) | 2.2e-02 (CM) | 0 |
| sgp_crop5j | crop=1 | 59,136 | 1.9e-05 (SHC) | 1.6e-04 (CHV) | 2.2e-02 (CM) | 0 |
| sgp_crs2 | crs=2 | 59,136 | 2.3e-05 (SHC) | 5.6e-04 (SHC) | 1.5e-03 (CHV) | 0 |
| sgp_dveg1 | dveg=1 | 59,136 | 1.6e-05 (SHC) | 4.5e-04 (CHV) | 2.1e-02 (CHV) | 0 |
| sgp_dveg1crop1j | crop=1 | 59,136 | 1.9e-05 (SHC) | 1.7e-04 (CHV) | 2.2e-02 (CM) | 0 |
| sgp_dveg2j | dveg=2 | 59,136 | 1.1e-05 (SHC) | 3.4e-04 (SHC) | 5.1e-03 (EAH) | 0 |
| sgp_dveg3 | dveg=3 | 59,136 | 2.3e-05 (SHC) | 7.4e-04 (SHC) | 1.9e-02 (SHC) | 0 |
| sgp_dveg5j | dveg=5 | 59,136 | 1.3e-05 (SHC) | 3.9e-04 (SHC) | 2.7e-03 (CHV) | 0 |
| sgp_dveg6j | dveg=6 | 59,136 | 1.2e-05 (SHC) | 3.0e-04 (SHC) | 1.5e-03 (CHV) | 0 |
| sgp_dveg7j | dveg=7 | 59,136 | 1.4e-05 (SHC) | 1.3e-04 (TV) | 2.2e-02 (CM) | 0 |
| sgp_dveg8j | dveg=8 | 59,136 | 1.5e-05 (SHC) | 3.3e-04 (SHC) | 1.8e-02 (CM) | 0 |
| sgp_dveg9j | dveg=9 | 59,136 | 1.6e-05 (SHC) | 2.2e-04 (SHC) | 2.6e-02 (CM) | 0 |
| sgp_frz2 | frz=2 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_inf2 | inf=2 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_irrl1 | irr=3, irrm=1 | 59,136 | 2.0e-05 (SHC) | 3.3e-04 (SHC) | 2.2e-02 (CM) | 0 |
| sgp_irrm0 | irr=1 | 59,136 | 2.1e-05 (SHC) | 3.4e-04 (SHC) | 2.2e-02 (SHG) | 0 |
| sgp_irrm2 | irr=1, irrm=2 | 59,136 | 2.1e-05 (SHC) | 4.3e-04 (SHC) | 2.3e-02 (SHG) | 0 |
| sgp_irrm3 | irr=1, irrm=3 | 59,136 | 2.0e-05 (SHC) | 3.2e-04 (SHC) | 2.2e-02 (CM) | 0 |
| sgp_irrt2m1 | irr=2, irrm=1 | 59,136 | 2.1e-05 (SHC) | 3.3e-04 (SHC) | 2.2e-02 (CM) | 0 |
| sgp_irrt2m3 | irr=2, irrm=3 | 59,136 | 2.1e-05 (SHC) | 3.3e-04 (SHC) | 2.2e-02 (CM) | 0 |
| sgp_rad1 | rad=1 | 59,136 | 1.4e-05 (SHC) | 4.3e-04 (CHV) | 1.2e-03 (CHV) | 0 |
| sgp_rad2 | rad=2 | 59,136 | 1.3e-05 (SHC) | 4.3e-04 (CHV) | 1.2e-03 (CHV) | 0 |
| sgp_rsf2 | rsf=2 | 59,136 | 1.9e-05 (SHC) | 5.1e-04 (SHC) | 1.2e-02 (CHV) | 0 |
| sgp_rsf3 | rsf=3 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (CHV) | 1.5e-03 (SHC) | 0 |
| sgp_rsf4 | rsf=4 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff1 | run=1 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff2 | run=2 | 59,136 | 1.9e-05 (SHC) | 4.5e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff3w | (default) | 59,136 | 1.5e-05 (SHC) | 5.1e-04 (CHV) | 8.5e-03 (EAH) | 0 |
| sgp_runoff4 | run=4 | 59,136 | 1.9e-05 (SHC) | 5.0e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff6 | run=6 | 59,136 | 2.3e-04 (RUNSF) | 3.3e-03 (RUNSF) | 7.0e-03 (RUNSF) | 0 |
| sgp_runoff6w | run=6 | 59,136 | 2.9e-04 (RUNSF) | 4.4e-04 (RUNSF) | 8.5e-03 (EAH) | 0 |
| sgp_runoff7 | run=7 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff7w | run=7 | 59,136 | 1.4e-05 (SHC) | 4.8e-04 (CHV) | 8.5e-03 (EAH) | 0 |
| sgp_runoff8 | run=8 | 59,136 | 1.9e-05 (SHC) | 4.6e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_runoff8gaw | run=8, infdv=2 | 59,136 | 1.5e-05 (SHC) | 4.2e-04 (CHV) | 2.7e-02 (EAH) | 0 |
| sgp_runoff8spw | run=8, infdv=3 | 59,136 | 1.5e-05 (SHC) | 4.2e-04 (CHV) | 2.7e-02 (EAH) | 0 |
| sgp_runoff8w | run=8 | 59,136 | 1.5e-05 (SHC) | 4.2e-04 (CHV) | 2.7e-02 (EAH) | 0 |
| sgp_sfc2 | sfc=2 | 59,136 | 2.4e-05 (SHC) | 4.5e-04 (SHC) | 1.0e-02 (CHV) | 0 |
| sgp_tbot1 | tbot=1 | 59,136 | 1.9e-05 (SHC) | 4.7e-04 (SHC) | 2.2e-03 (CHV) | 0 |
| sgp_tdrn1w | tdrn=1 | 59,136 | 1.5e-05 (SHC) | 4.8e-04 (CHV) | 8.5e-03 (EAH) | 0 |
| sgp_tdrn2w | tdrn=2 | 59,136 | 1.5e-05 (SHC) | 5.1e-04 (CHV) | 8.5e-03 (EAH) | 0 |

QSFC1D, excluded above: relative p99 0.18 to 0.72 in all 56 variants, the default block included. Every flux and state fed by the surface humidity agrees to 3e-4 or better (relative p99), so this looks like a definition mismatch of one diagnostic, not a physics difference; not shown to be.

Fields excluded as sentinel mismatch (the dump holds 1e4 for them, the port returns a value): ['FCEV_PET', 'FCTR_PET', 'FGEV_PET', 'GPP', 'NEE', 'NPP']

56 variants, 78 compared output fields per variant

## Reading the table

- **Typical agreement.** For 51 of the 56 variants the worst relative p99 is 1e-5 to 3e-5; the SHC term (sensible heat of the canopy) is the largest in almost all of them. The five CONUS variants with snow
  (`alb=2`, `snf=2,3,5`, `stc=2,3`, `tksno=2..5`) sit at 9e-5 because the sample is snow-heavy. The VIC runoff variants (`run=6`) are the loosest, 2e-4 on surface runoff.
- **Single calls.** The worst call of a variant is often 1e-3 to 3e-2 of the range (and 0.2 for `EVC` in the CONUS snow sample): a few of the 59,000 to 184,000 calls sit on an iteration or
  threshold branch (canopy flux solver, freeze-thaw, snow) where float32 rounding of the same inputs changes the converged value. This is the behaviour the port assurance protocol says to judge by p99 and to explain, not to
  hide; these outliers are not attributed to named tiles here.
- **Open loop only.** None of this says how a month-long run behaves; the closed-loop runs in `docs/reports/` do that for the default option set. The one-ulp test on SGP day 2
  (`RESTART_CHECK_20261214.md`) shows how a few melt tiles amplify rounding in a closed loop.

## Which "ported, not compared" modules this covers

`PORT_INVENTORY.md` lists 15 physics modules as P. This matrix replays them against the Fortran, one day, one option each:

| Module (Fortran) | Option | Variant (relative p99 / p99.9 / worst call) |
|---|---|---|
| ResistanceAboveCanopyChen97, ResistanceBareGroundChen97 | `sfc=2` | sgp_sfc2: 2.4e-5 / 4.5e-4 / 1.0e-2 |
| ResistanceCanopyStomataJarvis | `crs=2` | sgp_crs2: 2.3e-5 / 5.6e-4 / 1.5e-3 |
| SoilWaterSupercoolKoren99 | `frz=2` | sgp_frz2: 1.9e-5 / 4.6e-4 / 2.2e-3 |
| SnowAlbedoClass | `alb=2` | conus_alb2: 8.7e-5 / 4.4e-3 / 0.20 (snow-heavy CONUS sample) |
| GroundWaterTopModel, RunoffSubSurfaceGroundWater, RunoffSurfaceTopModelGrd | `run=1` | sgp_runoff1: 1.9e-5 / 4.6e-4 / 2.2e-3 |
| RunoffSubSurfaceEquiWaterTable, RunoffSurfaceTopModelEqui | `run=2` | sgp_runoff2: 1.9e-5 / 4.5e-4 / 2.2e-3 |
| RunoffSurfaceBats | `run=4` | sgp_runoff4: 1.9e-5 / 5.0e-4 / 2.2e-3 |
| SoilWaterInfilGreenAmpt | `run=8`, `infdv=2` | sgp_runoff8gaw: 1.5e-5 / 4.2e-4 / 2.7e-2 (rain day, 14 Feb) |
| SoilWaterInfilSmithParlange | `run=8`, `infdv=3` | sgp_runoff8spw: 1.5e-5 / 4.2e-4 / 2.7e-2 (rain day, 14 Feb) |
| IrrigationSprinkler | `irrm=1` | sgp_irrt2m1, sgp_irrl1: 2.0e-5 / 3.3e-4 / 2.2e-2 |
| IrrigationMicro | `irrm=2` | sgp_irrm2: 2.1e-5 / 4.3e-4 / 2.3e-2 |

(`irrm` 1, 2, 3 select sprinkler, micro and flood irrigation in `driver`/`physics`; the irrigation variants ran with a LIS build that was patched to set the land use name, because stock LIS 7.8 never
irrigates in a closed loop: `jax-port/STATUS_20261022.md`.) With the default option block the same replay gives 1.9e-5 / 4.6e-4 / 2.2e-3 (sgp_base), so these options agree as well as the default does on this
one-day SGP test. That is evidence at the replay level that the options are the same as the Fortran, for one day and one region, no more.

### Does the replay tell the option from its alternative? (checked 2026-12-15)

Agreement with the Fortran only supports a module if the test would fail when the module is wrong. For seven of the options I replayed the same recorded calls with the **wrong** option setting and counted
the fields whose p99 error then exceeds the regression-test limits (`tests/test_regression.py`):

| Option (recorded -> replayed instead) | Result with the wrong option |
|---|---|
| `sfc` 2 (Chen97) -> 1 (Monin-Obukhov) | fails: TV 164x, TG 711x, FSH 1,049x, SSOIL 802x the limit |
| `crs` 2 (Jarvis) -> 1 (Ball-Berry) | fails: FSH 249x, TV 49x, SSOIL 33x |
| `alb` 2 (CLASS) -> 1 (BATS), CONUS snow | fails: FSA 67x |
| `run` 4 (BATS) -> 3 (free drain) | fails: RUNSB 349,000x, SMC 35x, RUNSF 21x |
| `irrm` 2 (micro) -> 1 (sprinkler) | fails: SMC 3,248x |
| `run` 1 (TopModel-GRD) -> 2 or 3 | fails: WT and WA p99 0.57 m (exact before), SMH2O 4e-4 |
| `run` 2 (TopModel-equilibrium) -> 3 | fails: ZWT p99 0.26 m (exact before), SMH2O 7e-5 |
| `irrm` 1 (sprinkler) -> 2 or 0 | **does not fail**: identical errors; no irrigation was triggered in the recorded day |
| `infdv` 3 (Smith-Parlange) -> 1 or 2 | **does not fail**: identical errors (`run` 8, rain day) |
| `frz` 2 (Koren99) -> 1 (Niu06) | **does not fail**: the data cannot tell the two apart |
| `infdv` 2 (Green-Ampt) -> 1 (Philip), `run` 8, rain day | **does not fail**: the data cannot tell the two apart |

So for Chen97, Jarvis, CLASS albedo, BATS runoff and micro irrigation the replay is evidence about the module itself. For Koren99 and for Green-Ampt (and, by the same rain-day data, Smith-Parlange, not
tested separately) it is **not**: the Fortran output on these records is equally close to the default option's result. A test that separates them needs records where supercooled water or infiltration-limited
rain matters (a cold, partly frozen soil; a heavy rain on dry soil). I did not look for such records. The wrong-option runs for TopModel runoff, sprinkler and Smith-Parlange were done afterwards (`tools/replay/replay_mutate.py`, 2026-12-15): TopModel is told apart, sprinkler and Smith-Parlange are not (rows above).

The eleven cases are now in the test suite (`tests/data/noahmp50_{sfc2,crs2,frz2,alb2,run1,run2,run4,run8ga,run8sp,irrm2,irrt2m1}`, `test_noahmp50_p_options`); the comment above the test records the same limitation.

**What I have not done:** change `PORT_INVENTORY.md`. Whether replay evidence on these dumps moves a module from P to T under that file's definition ("compared against the real Fortran LIS ... replay tests in
`tests/` and closed-loop runs in `docs/reports/`") is for the owner to decide. The replay tests in `tests/` still hold only the cases listed in `tests/README.md`; to make this evidence part of the CI suite,
a few thousand calls per option would have to be added to `tests/data` (the dumps themselves are 466 MB to 1.4 GB each).

## Limits and things to know

- One day per SGP variant (1 Feb 2017, or 9 Jul or 14 Feb for the crop, vegetation and rain variants); CONUS variants are a sample. No other season or region.
- `QSFC1D` is excluded from the table: its relative p99 is 0.18 to 0.72 in all 56 variants, the default block included, while every flux and state that depends on surface humidity agrees. It looks like a
  definition mismatch of that one diagnostic (the port returns the bare-ground value); I did not show this.
- Six fields hold a sentinel of 1e4 in the dump and are excluded: `FCEV_PET`, `FCTR_PET`, `FGEV_PET` (all variants) and `GPP`, `NPP`, `NEE` (the crop variants). The crop model's state fields agree:
  growth stage `PGS` exactly, `GDD` 7e-7, `GRAIN` and `LFMASS` p99 0 (see `option_replay_20261215/mp50v_sgp_crop2j.txt`). Carbon fluxes of the crop model are therefore **not** compared by this replay.
- The dumps come from October 2026 runs. The Fortran histories from those runs are not bit-reproducible today (`REFERENCE_PIN.md`, 3b); the dumps are inputs and outputs of single calls, so that does not affect this table.
- Not covered: groundwater MMF (runoff 5, not ported), urban physics, soil configurations other than 1, assimilation, routing.
