# Fortran reference pin for the expansion work (branch expand-noahmp50-depth)

Written 2026-12-14 by a Claude Code session for G. Tamkin. Status: DRAFT, read-only inspection of files on the shared filesystem; nothing was compiled or run. Review by: before any new agreement table cites this reference. Gate: G0 in `PORT_ASSURANCE.md` (fix the reference before testing).

## 1. What the reference is

| Item | Value | How known |
|---|---|---|
| LISF source | NASA-LIS/LISF commit `95ae9791a` (the clone at `projects/LISF`) | `git rev-parse` in the clone |
| Noah-MP 5.0 physics | NCAR/noahmp `release-v5.0-LIS`, commit `0cd3385` (one modified file, section 3) | `git rev-parse` in the build's submodule |
| Build tree | `/panfs/ccds02/nobackup/people/gtamkin/dev/lisf_build/lis` (a copy; not a git repository) | listing |
| Toolchain | GNU 14.2.0 (module `gcc/14.2.0`), serial, no MPI; ESMF 8.8.0 mpiuni; `lisf_deps/env_gnu14.sh` (written 2026-10-21), `env_lis.sh` | file headers and listing |
| Build-tree binary | `lisf_build/lis/make/LIS` (file date 2026-10-24 14:21), sha256 `4fa47b0b5f01aa499a77b4f2888b43a126a6ac588f1986f016833049364328f1`; identical to `lisf_run/LIS_mp50_dump` (file date 2026-10-23 16:51), the dump build used for the `mp50v_*` runs | `sha256sum` |
| Irrigation binary | `lisf_run/LIS_mp50_irr`, sha256 starts `240c2f02…`; differs from the above; built with the irrigation patch (`NoahMP50_main.F90.orig_irr` is in the tree) that the current source no longer carries, so it is not reproducible from this tree | `sha256sum`, listing |
| Other binaries | `LIS_mp50_mpi` (sha256 starts `46fe8631…`, 2026-11-03), `LIS_mp_hy` (`26ff5828…`, 2026-10-22), `LIS_hy_dbg` (`4c18ef5a…`) | `sha256sum` |
| Older binary | `lisf_run/LIS` and `lisf_run/conus/LIS` (identical), built 2026-10-21, sha256 `2b9bdec154e3c43ed2af54ba0ce1e1a1bb2063f26d01af81e5bdc0cd63c20d4d` | `sha256sum` |
| Plugin | `SM_NOAHMP_5_0` is defined in `make/LIS_plugins.h` | grep |
| Fortran runs | `/panfs/.../dev/lisf_run/` (377 GB): `mp50v_*` option variants (SGP and CONUS), `mp50_rst_mar1`, `rst_a`, `rst_b`, `rst_full`, `conus_hy`, `LIS_mp_hy`, MPI builds `LIS_mp50_mpi*` | listing |

## 2. How the build source differs from the clone's `lis/`

Compared with `diff -rq`, ignoring `.o`, `.mod`, `.d`, `.a`, `.log`, `*.orig*`.

- **Noah-MP 5.0 LIS driver directory (`lis/surfacemodels/land/noahmp.5.0/`, excluding `phys/`): identical to the clone**, apart from the extra file `NoahMP50_main.F90.orig_irr`. The driver files carry no current patch.
- **Routing (relevant to HYMAP2):** `HYMAP2_model_core.F90` and `HYMAP2_routingMod.F90` carry serial-build fixes ("serial-build fix (jax-port)": the global sequence is set equal to the local one, `LIS_routing_gdeltas` is set without MPI). `HYMAP3_routing_writerst.F90` also differs (the position of an `#if (defined SPMD)`); the full diff was not read.
- **Plugins:** `LIS_lsmda_pluginMod.F90` registers Noah-MP 4.0.1 with Synthetic SM (for the twin experiment). Nothing for Noah-MP 5.0.
- **Other models** (CLSM, Mosaic, Noah 3.3, 3.9, Noah-MP 4.0.1 setup) carry dump hooks (`jaxdump_*`) and small edits. Not relevant to Noah-MP 5.0 and not examined.
- No other differences were found outside `make/`, which holds the generated configuration.

## 3. The one 5.0 physics change

In the NCAR submodule (`phys/noahmp`, at `0cd3385`), `drivers/lis/NoahmpDriverMainMod.F90` is modified: 1,857 insertions and 247 deletions, last written 2026-10-23 16:50, before the newest binary. It is the call-dump hook (`tools/lis_patches/make_noahmp50_hook.py`, `jaxdump_mp_mod.F90`). The hook's dump output is controlled elsewhere; I did not read it.

## 3a. Stock build and the hooked-versus-stock check (2026-12-14)

**Stock build** (`/panfs/ccds02/nobackup/people/gtamkin/dev/lisf_stock`, 822 MB, 12,078 files): `git archive` of the clone's `lis/` at `95ae9791a`, NCAR/noahmp `0cd3385` with `NoahmpDriverMainMod.F90` reverted to the committed version (`git status` clean), the same generated `make/` files as `lisf_build`. binary sha256 `f5254ab4a7dfe7407a25ee9e0cb252720cbd6d59219839d6177d09500fc7ee49`.

Edits needed to build it in a serial configuration (none in Noah-MP 5.0 code):
- `noahmp.4.0.1/NoahMP401_setup.F90`: the `#if (!defined HIDE_MPI)` guard around an MPI block, copied from `lisf_build`.
- `routing/HYMAP3_router/HYMAP3_routing_writerst.F90`: copied from `lisf_build` (moves an `#if (defined SPMD)`; also changes `gtmp1(:,m) = var(:)` to `var(:,m)`).
- Link line: `-lrt` added by a command-line `LDFLAGS` override (`libesmf.so` needs `shm_open`).
- Environment: `module load comp/gcc/14.2.0` (GNU Fortran 14.2.0). The module names in `lisf_deps/env_gnu14.sh` (`gcc/14.2.0`, `cmake/3.24.2`) no longer exist on Discover, so that file cannot be sourced today as written (cmake is needed only to rebuild the dependencies).

**Check:** `mp50v_sgp_base`'s `lis.config` (Noah-MP 5.0, SGP, coldstart, 2017-02-01 00:00 to 02-02 00:00, defaults) with only the output interval changed to 1 hr. Run in `.../dev/lisf_cmp/{hooked,stock}` with `LIS_mp50_dump` (sha256 `4fa47b0b…`) and the stock binary.

**Result:** 24 history files, 51 variables each. Comparing the raw bytes of every variable (`tools/compare/h5_bitwise_compare.py`), **0 of 24 files differ**. Positive control: two different hours of the same run differ in 26 of 51 variables, so the method detects differences. File-level bytes differ only in the header (the "created on date" attribute and the 4-byte HDF5 header checksum that follows from it).

Limits: one day, winter, 616 tiles, default option block, no restart, no routing, no irrigation. It shows the dump hook does not change history output in this case, not that it never does.

Note on method: a first attempt used `ncdump -p`, which this Discover `ncdump` does not accept; it compared two empty streams and reported "0 differences". That result is void and was discarded.

### 3b. Option variants, hooked vs stock (2026-12-14)

The 46 SGP option-variant configurations in `lisf_run/mp50v_sgp_*` (the hooked-build runs from 2026-10-23 and 24: runoff 1 to 4 and 6 to 8, dveg 1 to 3 and 5 to 9, crops 2 to 5, btr, crs, frz, inf, rad, rsf, sfc, tbot, tile drainage, and the irrigation cases) were rerun on 2026-12-14 with both binaries: `LIS_mp50_dump` (hooked) and the stock binary. Each is one day, history every 6 hours (4 files, 51 variables).

**Result:** all 46 variants are bit-identical between the hooked and the stock rerun (0 of 4 files differ in every variant; the control, two different times of the same run, differs in 34 variables each time). The irrigation variants compare the two binaries only, since neither carries the irrigation patch, so they are a hook check, not an irrigation test. Not covered: CONUS variants (no saved history), options not in this list, any run longer than one day.

**The October histories are not a bitwise reference today.** The same hooked binary rerun on `mp50v_sgp_base` today differs from the saved 2026-10-23 history by one float32 step in the last file (for example AvgGrndT_inst by 3.05e-5 K, Albedo_inst by 3e-8), and the stock rerun differs from the saved history in 46 of 46 variants in the same way. Cause not determined. Candidates, none tested: a different node CPU (glibc 2.31 `libm` may pick different code paths by CPU), changed input files, a different environment. Consequence: use these histories only at float32 level (p99), as the existing tables do.

## 4. What is NOT established (do not claim these)

1. That the instrumented driver changes no number **beyond the case in section 3a**. Sections 3a and 3b show the hooked and the stock build agree bit for bit on one SGP day (default options), on a two-day restart case, and on 46 option variants (one day each). Seasons other than winter and July, CONUS, routing and runs longer than two days were not run on the stock build.
2. Which binary produced which run directory in `lisf_run/`. By file date, the `mp50v_*` runs (2026-10-23) follow `LIS_mp50_dump` (16:51); this is not a proof. Each directory needs its binary checked before use.
   - **HYMAP2:** `conus_hy` is Noah-MP **4.0.1**, not 5.0. No Noah-MP 5.0 + HYMAP2 Fortran reference was found.
   - **Restart:** `rst_a`, `rst_b`, `rst_full` (2026-10-22) predate every 5.0 binary and have no config; they are not 5.0 references. The only 5.0 restart case found is `mp50_rst_mar1` (a dump run, start mode restart, 2017-03-01, one day).
3. That the build-tree binary was built from exactly this source state. The `phys` driver edit (2026-10-23 16:50) precedes the dump binary (16:51), which is consistent, but not a proof; `compile14.log` is 67 bytes and holds no build record.
4. The serial HYMAP2 fixes: they change only global-sequence bookkeeping for a serial build. Whether they alter streamflow against a stock MPI build is not tested.
5. R's own Fortran reference (his 76,180-tile case) is a different run and build. This pin concerns our reference only.

## 5. Next steps before using this reference

- Run a stock build (no hook) of commits `95ae9791a` and `0cd3385` on the SGP example and compare it with the hooked build (item 1).
- Match each directory in `lisf_run/` that will be used for restart, HYMAP2 or an option branch to its binary (item 2).
- Record the exact `lis.config` for every reference run in `configs/`, with paths as environment variables as in `DATA_AND_PATHS.md`.
