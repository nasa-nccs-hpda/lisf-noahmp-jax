# User manual

For someone who knows LIS and Noah-MP but has not used this package, and has not used an AI agent. **Start with `README.md`** (the commands); come here for what things mean, what you can change, what to expect, and what to do when your experiment needs more. Platform: Discover.

Hints are marked **LIS hint**, **Noah-MP hint** and **Agent hint**.

Contents: 1 What this is · 2 Your first run, step by step · 3 Running your own case and reading the output · 4 What you can change · 5 Parameters · 6 Performance · 7 Why the output differs from the Fortran · 8 When your experiment needs something not ported · 9 Working with an AI agent · 10 Glossary · 11 Troubleshooting

## 1. What this is

The Noah-MP 5.0 land surface model, as LIS 7.8 runs it, rewritten in JAX (Python) so it runs on a GPU. It reads the files you already use and writes LIS-style history files. It replaces the *program*, not your *inputs*.

```
                 LIS (Fortran)                              this package (Python / JAX)
  inputs   lis.config                          ------>    the same lis.config
           LDT parameter file  lis_input...nc  ------>    the same file
           NoahmpTable.TBL                     ------>    the same file
           NLDAS-2 forcing (GRIB or netCDF)    ------>    the same files
  job      sbatch lis.batch.job                           sbatch scripts/discover/r_case_a100.sbatch
             mpirun -n 60 ./LIS -f lis.config               lisf-noahmp-jax -C <case dir> lis.config
             (60 MPI ranks on CPU nodes)                    (one process, one GPU or a few CPU cores)
  output   OUTPUT/SURFACEMODEL/YYYYMM/         ------>    the same layout and file names,
             LIS_HIST_YYYYMMDDHHMM.d01.nc                   the variables the output table selects (section 3)
  restart  LIS_RST_*.nc                        ------>    written at the end of the run, read with Start mode: restart
```

What is not here: the rest of LIS (other land models, other forcings, assimilation as validated science, routing, parallel runs) and the tools around it (LDT, LVT). `docs/PORT_INVENTORY.md` lists, file by file, what of Noah-MP 5.0 is ported and tested.

**LIS hint.** A LIS run is defined by `lis.config`. Here too: no new input format, no compile step. Change a text file, rerun.

## 2. Your first run, step by step

Follow `README.md`. What each step is doing, and what to expect:

1. **Build the environment on a login node.** Python packages (JAX, netCDF4, pygrib) come from PyPI, which compute nodes cannot reach. The result is a `.venv` folder in the repository. *You should see* the final import line print versions and no error.
2. **Run the 5-day example as a batch job.** `sbatch` hands the job to Slurm; the output file `example_a100_<jobid>.out` appears in the directory you submitted from. The job runs a small case (28 x 22 cells, Southern Great Plains, January 2017), then compares with Fortran output that ships with the package. *You should see* one `PASS` per variable and `RESULT: PASS`. The first model step takes about a minute because JAX compiles the model once; after that each step takes about 0.03 s.
3. **Check what PASS means.** For each variable the job prints `p99 |JAX - Fortran|` (the 99th percentile of the absolute difference over all cells and times) against a limit that was fixed *before* the runs. The weather inputs must match exactly; model fields agree at float32 rounding level, not bit for bit (section 7).

**Agent hint.** If a step fails, paste the last 20 lines of the output file to your agent (section 9) and ask what it means. That is a good first use.

## 3. Running your own case and reading the output

```bash
lisf-noahmp-jax-check-config -C <case dir> <your lis.config>     # first
export R_CASE=<case dir>  R_CFG=<your lis.config name>  R_REF=<your Fortran history dir>  DISCOVER_WORK=<scratch>
sbatch -A <account> -C rome scripts/discover/r_case_a100.sbatch
python tools/compare/plot_diff.py $DISCOVER_WORK/rcase/diff_<jobid>.npz figs      # optional
```

`r_case_a100.sbatch` uses your `lis.config` with five lines rewritten (`scripts/discover/mkcfg.py`): the ending year, month and day, the `Output directory` and the `Diagnostic output file` (README step 3 shows them). To change anything else, edit a copy of your `lis.config` and run `lisf-noahmp-jax -C <case dir> <copy>` inside your own `sbatch` script modelled on the one in `scripts/discover/`. `R_CASE` is the directory that your `lis.config`'s relative paths refer to (parameter file, tables, forcing).

**The output.** Files named `<output dir>/SURFACEMODEL/YYYYMM/LIS_HIST_YYYYMMDDHHMM.d01.nc`. The time in the name is the *end* of the output interval (hourly output: the first file is `...010100`). **The variables written are the ones the `Model output attributes file` selects, as in LIS** (`select?` = 1), named by its `timeavg?` column: `0` gives `<name>_inst` (the last defined value of the interval), `1` gives `<name>_tavg` (the mean of the defined values), `2` gives both, `3` gives `<name>_acc` (their sum); `min/max?` adds `<name>_min` and `<name>_max`. The `units` column picks between a rate (`kg/m2s`) and an amount (`kg/m2`) for `Qs` and `Qsb`, and a `signconv` (`UP` or `DN`) different from the model's flips the sign, as in LIS. The `std?` column is not supported (reported by `lisf-noahmp-jax-check-config`). Variables the table selects that the port does not produce are listed at the start of the run and by the checker (for example `BARE2MT`, which the LIS Noah-MP 5.0 history does not write either). `_f_` marks the forcing that went in. Non-land cells hold `-9999`. Units are in each variable's `units` attribute; they are the ones LIS writes (`Albedo` and `Snowcover` are fractions, unit `-`; `Qs` and `Qsb` are `kg m-2 s-1` as rates). Variables the port can write:

| Variable | Meaning | Units |
|---|---|---|
| `Qle`, `Qh`, `Qg` | latent, sensible, ground heat flux | W m-2 |
| `Swnet`, `Lwnet` | net shortwave and longwave radiation | W m-2 |
| `Evap`, `ECanop`, `TVeg`, `ESoil`, `SubSnow` | total evapotranspiration, canopy evaporation, transpiration, soil evaporation, snow sublimation | kg m-2 s-1 |
| `Qs`, `Qsb` | surface and subsurface runoff | kg m-2 s-1 (rate) or kg m-2 (amount), by the table's `units` |
| `Rainf`, `Snowf`, `Rainf_f` | rain and snow after the partition, forcing precipitation | kg m-2 s-1 |
| `SWE`, `SnowDepth`, `TWS`, `CanopInt` | snow water equivalent, snow depth, terrestrial water storage, canopy water | kg m-2 (= mm), m, mm, kg m-2 |
| `Snowcover`, `Albedo`, `Greenness`, `Emiss_f`, `LAI`, `SAI` | snow-covered fraction, albedo, vegetation fraction, emissivity, leaf and stem area index | - |
| `SoilMoist`, `SmLiqFrac`, `RelSMC`, `SoilTemp`, `SnowTProf` | by layer (4 soil layers; 0.1, 0.3, 0.6 and 1.0 m thick in the example; 3 snow layers) | m3 m-3, m3 m-3, -, K, K |
| `VegT`, `VegCanopT`, `BareSoilT`, `AvgGrndT`, `AvgSurfT`, `RadT`, `VegT2m` | vegetation, canopy air, bare ground, ground, surface and radiative temperature, 2 m vegetation-part temperature | K |
| `Wind_f`, `Tair_f`, `Qair_f`, `Psurf_f`, `SWdown_f`, `LWdown_f` | the forcing | as LIS |
| `Landcover`, `Landmask`, `Soiltype`, `Elevation`, `RHMin` | static fields and minimum relative humidity | - , -, -, m, % |

The selection logic is in `src/lisf_noahmp_jax/driver/output_table.py`; section 4 lists what the port reads.

```python
import netCDF4 as nc, numpy as np
d = nc.Dataset("LIS_HIST_200811301200.d01.nc")
swe = np.ma.filled(d["SWE_inst"][:], np.nan)          # 2-D: north_south x east_west
soilt = np.ma.filled(d["SoilTemp_inst"][:], np.nan)   # 3-D: layer x north_south x east_west
```

**LIS hint.** A "tile" is one land cell with its dominant vegetation. With one tile per cell, as here, tile and cell are the same; the history files are gridded (`2d gridspace`).

**Noah-MP hint.** `SoilTemp` layer 1 is the top soil layer. The first thing to look at when two runs disagree is SWE and soil temperature in the snow zone, where thresholds make runs diverge (section 7).

## 4. What you can change, and what happens

Legend: **yes** = read and used; **limit** = used within a stated limit; **no** = ignored or rejected. `lisf-noahmp-jax-check-config` tells you which of these apply to your file.

| Setting (key in `lis.config` unless stated) | Status | Limits and why |
|---|---|---|
| Period: `Starting/Ending year ... second` | yes | Any period the forcing covers. `Start mode: coldstart` or `restart`. Long runs are fine; the cost is in section 6. |
| `Met forcing sources`, forcing directory | limit | `NLDAS2 grib`, `NLDAS2 netcdf`, `MERRA2` only. NLDAS-2 forcing is indexed on its 0.125 deg grid, so the domain must lie on that grid. |
| Domain and landcover/soil: `LIS domain and parameter data file` | limit | Any rectangle of the NLDAS grid (the example is 28 x 22 cells; yours is 76,180 land tiles). The file comes from LDT, which is not part of this package: a different domain, resolution or landcover means re-running LDT. |
| `Noah-MP.5.0 model timestep` and `soil timestep` | limit | Must be equal. 15 and 30 minutes are tested; others are accepted but untested. |
| `Surface model output interval` | limit | Whole hours (`1hr`, `3hr`, `1da`), a multiple of the model step. The command-line option `--hours N` overrides it. |
| `Output directory` | yes | History files go to `<dir>/SURFACEMODEL/YYYYMM/`. |
| Tiling: `Minimum cutoff percentage (...)` (six keys) | **no** | The port runs one tile per grid cell. Changing a cutoff changes nothing (an experiment with 0.05 -> 0.1 gave an identical table); the tiling comes from the LDT parameter file. `lisf-noahmp-jax-check-config` lists the six keys as one ignored line. |
| Output variables (`Model output attributes file`) | **yes (v0.3.3)** | The table selects the variables, the `_inst` / `_tavg` / `_acc` names, `_min` / `_max` and the rate or amount of `Qs` and `Qsb`, as in LIS. Not supported: `std?`. A selected variable the port does not produce (for example `BARE2MT`) is not written and is reported. Before v0.3.3 a fixed list was always written, with `_acc` for `Qs`, `Qsb`, `TotalPrecip`, `Tair_f_min`/`max` and albedo in percent. |
| Restart | limit | `Output model restart files: 1` writes one restart at the end of the run (the restart-interval key is not read). `Start mode: restart` with `Noah-MP.5.0 restart file` reads one. |
| Noah-MP 5.0 physics options | limit | Table below. |
| `Noah-MP.5.0 parameter table` (`NoahmpTable.TBL`) | yes | Section 5. |
| Soil layers | limit | Four layers only. The thicknesses are read, but only the standard ones were compared. |
| Initial conditions (soil temperature and moisture, skin temperature, LAI, water table, canopy water) | yes | Initial snow water and depth must be 0: a coldstart with snow is rejected. |
| `Noah-MP.5.0 domain resolution dx` | yes | Only `dx` is used; cells are taken as square (`dy` is ignored). |
| Ensembles, forcing and state perturbation, EnKF soil moisture assimilation, `Routing model: HYMAP2` | limit | Present, **not validated against the Fortran for Noah-MP 5.0**, no tests in this package. Treat as experimental. |
| Anything else in LIS: other land models, forcings, run modes, nests, MPI layout | **no** | Not part of this package. |

**Physics options (Noah-MP 5.0).** The first column gives the key suffix after `Noah-MP.5.0 `; the meanings are Noah-MP's own. "Compared" means the option was run against the real Fortran, in a replay test or a closed-loop run; the others run but have not been compared, so check them on your case before trusting them (section 8).

| Option (key suffix) | Values and meaning | Accepted | Compared with the Fortran |
|---|---|---|---|
| `dynamic vegetation option` | 1 to 9: 4 = table LAI with maximum greenness (usual for LIS); 7, 8, 9 take LAI from the LDT file; 2, 5, 6 predict LAI; see the Noah-MP documentation for the rest | 1 to 9 | 2, 4, 5, 6, 7, 8, 9 |
| `canopy stomatal resistance option` | 1 Ball-Berry, 2 Jarvis | 1, 2 | 1 |
| `soil moisture factor for stomatal resistance` | 1 Noah, 2 CLM, 3 SSiB | 1, 2, 3 | 1 |
| `surface runoff option` and `subsurface runoff and groundwater option` (set as a pair) | 1 SIMGM, 2 SIMTOP, 3 Schaake96, 4 BATS, 5 Miguez-Macho and Fan, 6 VIC, 7 XinAnJiang, 8 Dynamic VIC | 1, 2, 3, 4, 6, 7, 8 (**not 5**) | 3, 6, 7, 8 |
| `dynamic VIC infiltration option` | 1 Philip, 2 Green-Ampt, 3 Smith-Parlange (only with runoff 8) | 1, 2, 3 | 1 |
| `surface layer drag coefficient option` | 1 Monin-Obukhov, 2 Chen97 | 1, 2 | 1 |
| `supercooled liquid water option`, `frozen soil permeability option` | 1 NY06, 2 Koren99 | 1, 2 | 1 |
| `canopy radiative transfer option` | 1 gap=F(3D, cosz), 2 gap=0, 3 gap=1-Fveg | 1, 2, 3 | 3 |
| `snow surface albedo option` | 1 BATS, 2 CLASS | 1, 2 | 1 |
| `rain-snow partition option` | 1 Jordan91, 2 BATS, 3 Noah, 4 WRF couple, 5 wet bulb | 1, 2, 3, 5 | 1 |
| `snow thermal conductivity option` | 1 Yen1965, 2 Anderson1976, 3 constant, 4 Verseghy1991, 5 Yen1981 | 1 to 5 | 1 |
| `lower boundary of soil temperature option` | 1 zero flux, 2 Noah | 1, 2 | 2 |
| `snow&soil temperature time scheme option` | 1 semi-implicit, 2 fully implicit, 3 FSNO for TS | 1, 2, 3 | 1 |
| `glacier ice option` | 1 with phase change, 2 slab ice | not checked | 1 |
| `surface resistance option` | 1 Sakaguchi-Zeng, 2 Sellers, 3 adjusted Sellers, 4 option 1 plus snow term | 1 to 4 | 1 |
| `soil configuration option` | 1 dominant texture (2 to 4: other) | **1 only** | 1 |
| `crop model option` | 0 none, 1 Liu et al. 2016 | 0, 1 | 1 |
| `irrigation trigger option`, `irrigation method option` | 0 to 3 each | **off only** in the driver | the physics, by replay |
| `tile drainage option` | 0 none, 1 simple, 2 Hooghoudt | 0, 1, 2 | 1, 2 |
| `urban physics option` | 0 none | **0 only** | none |

Other restrictions the checker reports: coldstart with initial snow, a whole-domain crop class, more than one ensemble member with routing, more than one nest.

**Noah-MP hint.** If you change an option, change one at a time, and run the same change in LIS and in this package; the comparison tools (`tools/compare/`) work on the pair. An "accepted, not compared" option that agrees with the Fortran on your case is good evidence; one that does not is a finding worth reporting.

## 5. Parameters: what to change, what not to, how

**Where parameters live.** Almost all physical parameters are in `NoahmpTable.TBL`, read from the path in `lis.config` exactly as LIS reads it. It is a text file of Fortran namelist groups: vegetation parameters by class (`noahmp_modis_parameters`, `noahmp_usgs_parameters`: pick by the landcover scheme of your LDT file), radiation, global constants, irrigation, crop, tile drainage, and soil parameters by soil class. The landcover and soil class of each tile come from the LDT file. A few constants are fixed in the Python source (`src/lisf_noahmp_jax/physics/noahmp50_jax.py`), as they are in the Fortran.

**How to change them.** Edit a copy of the table and point `Noah-MP.5.0 parameter table` at it. No recompilation. Run LIS and this package with the same edited table and compare: that is the check that the edit did what you meant in both.

| Change | Advice | Why |
|---|---|---|
| Numeric values of existing entries (vegetation, soil, radiation, global) | **fine** | They are read at start and used; this is what the table is for. Values are not range-checked, so a physically impossible value is used as given and can produce NaN or runaway states, as in the Fortran. |
| One parameter at a time, then compare with LIS | **recommended** | Keeps a difference traceable. |
| Number of vegetation or soil classes, or the table's layout | avoid | The reader expects the standard layout for your landcover scheme; a changed layout is read wrongly or fails. |
| Landcover or soil of a tile (LDT file) | fine for values within the classes | The package reads the file; making a new one needs LDT. |
| Constants in the Python source | avoid unless you can rerun the replay tests | They are tested against recorded Fortran calls; a change can pass the tests and still be wrong (4 of 9 deliberate changes in snow and ice code went undetected; `tests/README.md`). |
| Soil layer count, a different soil timestep, initial snow | **do not** | Rejected by the driver: four layers only, the soil step must equal the model step, and a coldstart with snow is not supported. |
| Options marked "not compared" in section 4 | possible, **verify first** | They run, but nobody has compared them with the Fortran. |

**Noah-MP hint.** Edits to the *vegetation* table change a whole land-cover class everywhere; edits to a *soil* class change every tile of that class. Look at which classes dominate your domain before reading much into a regional change.

## 6. Performance

Measured on your experiment (your `lis.config`, 30-minute step, hourly history, 1 Oct to 1 Dec 2008, 76,180 tiles, one A100 40 GB), one run per row:

```
  Fortran LIS, 60 ranks (to 30 Nov)         |##################################################| 22 min 30 s
  JAX, first run (8 reader processes)       |############| 5 min 19 s to 5 min 27 s      4.2x
  JAX, later runs (compile cache, 16 readers) |#######| 3 min 12 s to 3 min 38 s      6 to 7x
```

| Phase (seconds) | first run | later run (compile cache) |
|---|---|---|
| setup | 16 | 4 |
| compile (first step) | 121 | 15 |
| model, the other 1,463 steps | 14 | 14 |
| read the GRIB forcing | 121 | 104 |
| write 1,464 history files | 37 | 46 |
| **whole job step** | **319** | **192** |

Three runs of each kind (first runs 319, 327, 322 s; later runs 215, 218, 192 s). The spread is mostly the time to write the files, which varies from 37 to 79 s with the load on the file system.

What this says. The model step itself takes about 14 seconds for two months, 7% of a later run. The rest is one-time compile (largely removed by a cache) and reading and writing files, which is disk time, not arithmetic. Converting the forcing to netCDF did not help (218 s). Adding reader processes helped little. So the remaining lever is I/O: fewer or larger output files (a longer output interval), or node-local scratch. These were not measured. The Fortran job's compute share was not separated, so no "model-only" ratio is claimed.

**Turn the compile cache on:** `export JAX_COMPILATION_CACHE_DIR=<a directory>` before the run; the first run fills it, later runs of the same setup (same grid, step, options) reuse it. `scripts/discover/r_case_speed.sbatch` shows it in use.

**Longer runs.** The fixed costs (setup, compile) are paid once; reading, writing and model scale with the period. If they scale linearly (an estimate, not a measurement), two years takes roughly 40 minutes against about 4.5 hours for the Fortran job at your job's pace of about 11 minutes per month.

**Where the time goes on CPU.** Without a GPU the same two months take 17 min 55 s on 16 CPU cores (3-hourly output, one run).

Other measurements, for different cases and baselines, are in `docs/reports/RESULTS.md`. Baselines there are our own Fortran builds; the comparison above is against your own run.

## 7. Why the output differs from the Fortran, and how to read it

Both models run in float32. Noah-MP has threshold behaviour (snow layers appear and vanish, soil freezes and thaws), so a rounding difference in one step can grow in a tile that sits near a threshold. On your experiment:

- the weather input (temperature, humidity, pressure, shortwave and longwave radiation) is **bit-identical** in every file, and wind speed agrees to 2e-6 m s-1 (rounding of the component sum);
- typical tiles agree at rounding level: p99 of the difference is 0.0017 mm for SWE, 0.0061 K for soil temperature (layer 1), 0.015 W m-2 for latent heat flux;
- the **worst** tiles are much larger: up to 6.6 mm SWE, 9.6 K soil temperature, and flux differences of several hundred W m-2 at single tile-hours. These are rare (488 of 111.5 million latent-heat values exceed 50 W m-2, 0.0004%), and they sit in the northern snow and freeze-thaw zone: the picture `plot_diff.py` draws shows it.

Replayed from the Fortran state the same tiles agree to 0.002 W m-2, and nudging the input by 3e-5 K gives the same drift in the Fortran itself: the difference grows from the physics' sensitivity, not from a different calculation. Judge agreement by the typical tile (p99) and look at the worst tiles separately. `tools/compare/diff_summary.py` and `plot_diff.py` do both. The p99 limits fixed before the runs are in `tests/` and `docs/PORT_ASSURANCE.md`.

**Noah-MP hint.** `Snowcover` flips between 0 and 1 at the threshold and can differ by 1.0 at a tile-hour while SWE differs by a hair. That is a threshold, not a bug.

## 8. When your experiment needs something that is not ported

`docs/PORT_INVENTORY.md` says, module by module, what is ported and tested (T), ported but not tested (P), or not ported (N). `lisf-noahmp-jax-check-config` tells you at the level of your `lis.config`.

```
  Does your experiment use only T features?                     --> run it (README)
        |
        no: uses P features (an option or path listed "not tested")
        |       --> run it on a small case AND the same case in LIS; compare with
        |           diff_summary.py; if p99 is at rounding level and the worst tiles are
        |           explainable, use it; otherwise it is a finding (section 7)
        |
        no: uses N features (assimilation, other land model, forcing, MPI, ...)
                |
                +--> is the GPU speed needed for this experiment?
                |        no  --> run it in LIS (Fortran) as before; this package is not in the way
                |        yes --> port it: the protocol below
```

**The protocol that worked for Noah-MP 5.0** (`docs/PORT_ASSURANCE.md` has the gates):

1. **Get a reference first.** Run the Fortran on a small case that exercises the feature. Record the inputs and outputs of the Fortran routine with hooks that patch a *build copy* of LIS, never the upstream clone (`tools/lis_patches/`). Without a reference run, do not port.
2. **Translate one module at a time** into JAX (`physics/`), keeping the Fortran structure so a reviewer can read the two side by side.
3. **Replay test against the recorded calls** (`tests/`, `tools/replay/`): limits fixed *before* you look, judged by p99 with the maximum reported and explained.
4. **Run it closed-loop** on your case against the Fortran (the comparison tools), then at least one other season.
5. **Break it on purpose** (`tools/mutation/`): a test that cannot detect a deliberate error is not a test of that code.
6. **A person who knows the physics reads the diff.** An agent can translate and test; it cannot judge whether the physics is right.

**Manual scrub, or an agent?** Use an agent for the volume work and a person for the judgement. An agent is good at: finding which Fortran modules a feature touches (the call graph; `tools/inventory/port_inventory.py` is a starting point), translating a module, writing the replay test, running the comparisons and reporting p99. A person must: decide the scope, supply or approve the reference runs and limits, and review the physics. Do not scrub the LISF repository by hand to find what to port; ask the agent for the list of modules and the call graph, and check it.

## 9. Working with an AI agent (for a first-time user)

**What it is.** A program driven by a language model that can read files, run commands and edit code in a folder you point it at, and shows you what it does. You give it a goal in plain language. It proposes steps and asks permission for risky ones. This package was built that way: one person directing an agent, with the Fortran as the referee.

**What it is not.** It is not an authority. It can be confidently wrong. Everything it claims must be backed by something you can look at: a test that passes, a number in a file, a comparison with the Fortran. The repository is set up so that is easy: tests, comparison tools, and rules in `AGENTS.md` that the agent reads when it starts (never edit the upstream LISF or NCAR sources; patches go to a build copy; judge agreement by p99; state the baseline for any speed claim).

**How to start.**
1. Run the agent where the code and the data live (a Discover login node, or a session that can reach it). Start it inside the repository folder so it finds `AGENTS.md`.
2. Ask it first to *read and explain*, before asking it to change anything: "Explain what `lisf-noahmp-jax-check-config` does for my `lis.config`" or "Which Fortran modules does the snow-albedo option touch, and which JAX function covers each? Use `docs/PORT_INVENTORY.md`."
3. Keep tasks small and testable. After each change, ask it to run the relevant tests and show you the output, and read the output yourself.
4. Commit often, so any step can be undone.

**What to ask, with examples you can copy.**
- *Understand:* "Read `docs/USER_MANUAL.md` section 4 and my `lis.config`. List every setting of mine that is ignored or limited, and say why."
- *Check a run:* "Here is the output of the comparison job. Which variables are worst, where are the worst tiles, and is that the snow zone? Draw the map with `tools/compare/plot_diff.py`."
- *Add an output variable:* "Add `Qs` accumulated as a new output variable. Show me the diff, run `tests/test_example_sgp.py`, and tell me which history files change."
- *Port an option* (a larger task, use the protocol in section 8): "Port the Noah-MP 5.0 sprinkler irrigation option to JAX in `physics/noahmp50_jax.py`. The Fortran is read-only under `lis/surfacemodels/land/noahmp.5.0` and the NCAR submodule; never edit it. Build a hook on the build copy that records inputs and outputs of the irrigation call for a one-day run, write a replay test with limits fixed before you look (p99; report the maximum and explain it), then run the case closed-loop against the Fortran and report p99 and the worst tiles. Follow `docs/PORT_ASSURANCE.md`. Stop and ask if the Fortran reference run does not exist."
- *Plan a port:* "My experiment uses data assimilation. List the Fortran files involved, which are ported, and what a port would need. Do not write code."

**How to check an agent's work.** (1) Did the tests run, and did you see the output? (2) Is every number it quotes in a file you can open? (3) Did it change only the files you expected (`git diff`)? (4) Does the physics make sense to *you*? Ask it to explain a change in your own terms before accepting it.

**What to avoid.** Do not give it credentials or paste tokens. Do not let it edit the upstream Fortran. Do not accept "it should work": ask for the run. Do not treat agreement on one case as validation: a different season, region or option can behave differently.

## 10. Glossary

| Term | Meaning here |
|---|---|
| LIS | the Land Information System, the Fortran framework that runs land surface models |
| `lis.config` | the text file that defines a LIS run; read unchanged by this package |
| LDT | Land Data Toolkit: makes the parameter file (domain, landcover, soil); not part of this package |
| tile | one land cell with its dominant vegetation (one tile per cell here) |
| history file | the output file written every output interval, `LIS_HIST_YYYYMMDDHHMM.d01.nc` |
| coldstart / restart | start from the initial values in `lis.config` / from a restart file |
| spin-up | running a model long enough for its slow stores (deep soil, snow) to settle before analysing |
| `_inst`, `_tavg`, `_acc` | instantaneous, time-averaged, accumulated output variable |
| p99 | the 99th percentile of the absolute difference; the agreement measure |
| T, P, N | ported and tested, ported not tested, not ported (`docs/PORT_INVENTORY.md`) |
| replay test | feed recorded Fortran inputs to the JAX code and compare its outputs with the recorded Fortran outputs |
| compile (JAX) | the first model step builds optimised GPU code once per run; a cache can keep it |

## 11. Troubleshooting

- **`sbatch`: invalid account or account/partition.** Your account has no association with the partition. List yours with `sacctmgr -nP show assoc user=$USER format=Account,Partition,QOS`; the A100 job needs `gpu_a100` (or an empty partition). Otherwise use the CPU script.
- **`salloc` with `--partition=compute --gres=gpu:1` fails.** The `compute` partition has no GPUs. Use `gpu_a100` with `-C rome`.
- **The run says a `lis.config` key has no effect.** Run `lisf-noahmp-jax-check-config`; keys it lists as ignored are not read.
- **A history variable you need is missing.** The variable list is fixed (section 4). Adding one means editing `driver/run_mp.py` (the `TAVG`, `INST`, `ACC` lists and the writer) and, if it needs a new model output, the physics. A good first task for an agent.
- **`RESULT: FAIL` on the example.** Send us the output file; it is a finding.
- **The first step is slow.** That is the one-time compile (45 to 120 s). A cache removes most of it (section 6).
- **The GRIB test skips.** The GRIB library is missing: install with `--extra grib`.
- **Differences at one tile are large.** Section 7; draw it with `plot_diff.py` and look at whether the tile is thin, near-freezing snow.
- **Who supports this?** No maintainer or support period is named yet (`docs/handoff.md`). The code is yours; the licence is Apache-2.0 plus the UCAR Noah-MP terms (`NOTICE`).
