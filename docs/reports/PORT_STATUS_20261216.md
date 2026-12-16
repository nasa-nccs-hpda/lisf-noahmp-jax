# LIS port status, 2026-12-16 (overnight, after rev 4)

All work is on branch `scope-a-irrigation` (pushed, from `framework-c`, merged with `expand-noahmp50-depth`). Nothing on `main`; no tag created.

## Results
- **Noah-MP 5.0 modules:** 57.0% T, 8.0% P, 35.0% N of 200 files (30,805 lines: 58.0% T). No P module remains among the physics options. Changed tonight: Koren99 (freeze campaign: right option agrees, wrong option STC p99 8.7 K / 2.6 K), sprinkler irrigation (patched-Fortran reference), Green-Ampt and Smith-Parlange (stress run; caveat below).
- **LIS 7.8 never irrigates with Noah-MP 5.0:** `NoahmpIO%LLANDUSE` is never set, so `FlagCropland` is false. `LISJAX_IRR_LIS_LANDUSE=1` reproduces that (replay then agrees); default is the documented physics. A LIS build patched with one line (`lisf_build_irr`) irrigates and the port reproduces methods 0-3. A note for the LIS developers is drafted in `docs/reports/IRRIGATION_LIS_LANDUSE_20261216.md`; not sent.
- **Infiltration:** Philip vs the other two is separated by about 1000x; Green-Ampt vs Smith-Parlange by about 1.5x only. In the stress runs surface runoff differs for 16% of calls under every option, Philip included (RUNSF p99.9 about 1e-3 of 0.05). Open; candidate cause the Fortran's uninitialised `DepthYTmp`.
- **Blocked:** MMF groundwater (4 modules, surface runoff option 5) cannot run in LIS here: `FDEPTH field not found in the LIS param file`; needs LDT groundwater parameters. EnKF reference for 5.0 and parameter estimation: LIS 7.8 has no 5.0 registration.
- **R's case, six variables (zenith change):** one cropland tile flipped at one hour; p99, p99.9 unchanged; see `era5_20261215/six_variables_rcase.txt`.
- **Scope B:** `lisf-noahmp-jax/docs/SCOPE_B_PLAN.md`: six models were ported in October (in `jax-port/`); ranked plan for the rest; nothing new ported.

## Mistakes
- Launching the copied `build.sh` relinked the original `lisf_build_mpi_o1/lis/LIS` (same size; sources untouched).
- A Fortran build from the Discover compiler failed on module-version mismatch; the working build is from the forest shell (compile only; runs on Discover).

## Waiting for you
Tags (framework-c, scope-a-irrigation, hymap2-units, expand-noahmp50-depth); whether to send the LLANDUSE note to the LIS developers (and the HYMAP2 note); whether the irrigation default should follow LIS (off) or the physics (on); whether to package the October ports of other models.
