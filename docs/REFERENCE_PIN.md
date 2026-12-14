# Fortran reference pin for the expansion work (branch expand-noahmp50-depth)

Written 2026-12-14 by a Claude Code session for G. Tamkin. Status: DRAFT, read-only inspection of files on the shared filesystem; nothing was compiled or run. Review by: before any new agreement table cites this reference. Gate: G0 in `PORT_ASSURANCE.md` (fix the reference before testing).

## 1. What the reference is

| Item | Value | How known |
|---|---|---|
| LISF source | NASA-LIS/LISF commit `95ae9791a` (the clone at `projects/LISF`) | `git rev-parse` in the clone |
| Noah-MP 5.0 physics | NCAR/noahmp `release-v5.0-LIS`, commit `0cd3385` (one modified file, section 3) | `git rev-parse` in the build's submodule |
| Build tree | `/panfs/ccds02/nobackup/people/gtamkin/dev/lisf_build/lis` (a copy; not a git repository) | listing |
| Toolchain | GNU 14.2.0 (module `gcc/14.2.0`), serial, no MPI; ESMF 8.8.0 mpiuni; `lisf_deps/env_gnu14.sh` (written 2026-10-21), `env_lis.sh` | file headers and listing |
| Newest binary | `lisf_build/lis/make/LIS`, built 2026-10-24 14:21, sha256 `4fa47b0b5f01aa499a77b4f2888b43a126a6ac588f1986f016833049364328f1` | `sha256sum` |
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

## 4. What is NOT established (do not claim these)

1. That the instrumented driver changes no number against an unmodified build. The hook is expected to only write dumps. Nothing here shows that it does not alter the physics path. A stock build of the same two commits, run on one SGP day and compared with the hooked build, would settle it.
2. Which binary produced which run directory in `lisf_run/`. The two binaries differ, and the older one predates the `phys` driver edit. Each `mp50v_*` and restart directory needs its binary checked (log dates, config) before it is used as a reference.
3. That the 24 Oct binary was built from exactly this source state. File dates are consistent with it but are not a proof; `compile14.log` is 67 bytes and holds no build record.
4. The serial HYMAP2 fixes: they change only global-sequence bookkeeping for a serial build. Whether they alter streamflow against a stock MPI build is not tested.
5. R's own Fortran reference (his 76,180-tile case) is a different run and build. This pin concerns our reference only.

## 5. Next steps before using this reference

- Run a stock build (no hook) of commits `95ae9791a` and `0cd3385` on the SGP example and compare it with the hooked build (item 1).
- Match each directory in `lisf_run/` that will be used for restart, HYMAP2 or an option branch to its binary (item 2).
- Record the exact `lis.config` for every reference run in `configs/`, with paths as environment variables as in `DATA_AND_PATHS.md`.
