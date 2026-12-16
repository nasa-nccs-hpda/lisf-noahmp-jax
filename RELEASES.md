# Releases and tags of `lisf-noahmp-jax`

Written 2026-12-15 by a Claude Code session for G. Tamkin. Describes the tags on `origin` (`nasa-nccs-hpda/lisf-noahmp-jax`) and how the branches relate to them. **Not in the repository**: nothing was merged into `main`; copy it into the repo when you decide where it belongs.
Rules in force: `v0.3.0`, `v0.3.1` and `v0.3.2` never move; a new tag only when the owner names it; `share_testers/` is not touched by the session.

## Which one to use

**`v0.3.6-lis-after-handoff4`** is the newest verified release (output follows R's table, routines named like the Fortran modules, about 11x faster with opt-in caches). `v0.3.2` is what R and the testers were given; `v0.3.3-lis-after-handoff1` is the step before v0.3.6.

## Tags on origin

| Tag | Commit | Date | What it is | Tarball (`git archive --prefix=lisf-noahmp-jax/`) |
|---|---|---|---|---|
| `v0.1.0`, `archive-2026-11-16` | c9a6f92 | 2026-11-16 | first delivery to the code owner; the same commit is also the archive of the full tree before the 2026-11-16 cleanup | not rebuilt |
| `v0.2.0` | 6f276fa | 2026-11-25 | Noah-MP 5.0 JAX port, single README, PASS/FAIL checker | not rebuilt |
| `v0.2.1` | f6a0348 | 2026-11-30 | ecCodes library, ADAPT/gpulogin fixes | not rebuilt |
| `v0.2.2` | ebd0305 | 2026-11-30 | Discover-only instructions, lis.config checker, port inventory, CPU-pinned tests | not rebuilt |
| `v0.3.0` | 2836fe1 | 2026-12-01 | first tester build; **frozen** | `deliver/superseded/` |
| `v0.3.1` | 09b93a5 | 2026-12-01 | the tester release (lightweight tag); **frozen** | in `share_testers/` (top level) |
| `v0.3.2` | 2b71c8d | 2026-12-14 | v0.3.1 plus check-config reports the tiling cutoff keys as ignored; **frozen**; given to R | `deliver/lisf-noahmp-jax-v0.3.2.tar.gz`, sha256 `c585d6bea803b67409d3ed321b72d076208f77246c113ba00270dc633898b1a7` |
| `v0.3.3-lis-after-handoff1` | 12c9b80 | 2026-12-14 | R's feedback item 1: history output follows the LIS output table (select, timeavg, min/max, units, sign); 21 selected variables that were never written now are; Albedo and Snowcover as fractions. Output is not bit-identical to v0.3.2 (compiled program changed), agreement table unchanged | `deliver/lisf-noahmp-jax-v0.3.3-lis-after-handoff1.tar.gz`, sha256 `04883d0a76c789590c14f7017f8b3d737100286c99397b9571e1be1780fd1fde`; record `RELEASE_v0.3.3-lis-after-handoff1.md` |
| `v0.3.6-lis-after-handoff4` | 1c074d6 | 2026-12-15 | v0.3.3 plus two changes merged without conflict: **R's feedback item 2** (routines named like the Noah-MP 5.0 Fortran modules, old names kept as aliases) and **speed** (R's experiment 373 s to about 32 s with opt-in caches filled; 185 s on a first run). Output byte-identical to v0.3.3 on the 10-day case | `deliver/candidates/lisf-noahmp-jax-candidate-combined-v034-v035-1c074d6.tar.gz`, sha256 `6785c711a1264f8fb00e9af322ca6d4646ed56621bef0698b18eebcb76c0da01` |

### v0.3.6 in more detail
- Example passes on an A100 (44 of 44 checks); 67 tests pass on CPU. The 10-day case is byte-identical to the v0.3.3 output (241 files, 0 differing). R's 61-day experiment with the caches filled: 33.1 s and 30.7 s, against the Fortran (60 ranks) 1,350 s (-97.6%) and v0.3.3's first run 373 s (-91.4%). The first run on a changed code, grid or GPU recompiles (about 128 s).
- The two caches (`LISJAX_EXEC_CACHE`, `LISJAX_FORCING_CACHE`) are **off** unless a directory is named. Other new environment variables: `LISJAX_FORCING_THREADS`, `LISJAX_WRITE_PROCS`, `LISJAX_ASSEMBLE_THREADS`.
- Not done in v0.3.6: the many-to-one routine splits and the Fortran variable names inside routines (`docs/FORTRAN_MODULE_NAMES.md` on the branch); R's land/water-fraction question; the full 61 days byte-compared; a fresh-install verification (it ran on the earlier v0.3.3 environment).
- Details: `docs/reports/PERFORMANCE_20261215.md`, `deliver/candidates/CANDIDATES_20261215.md`, `deliver/PORT_STATUS_20261215_rev4.md`.

## Branches that are not released (no tag)

| Branch @ commit | Based on | What it holds | Tarball |
|---|---|---|---|
| `fortran-modules` @ 59052a7 | v0.3.3 | the renames alone (inside v0.3.6) | `deliver/candidates/...candidate-fortran-modules-59052a7.tar.gz` |
| `perf-10x` @ ece2c17 | v0.3.3 | the speed work alone (inside v0.3.6) | `...candidate-perf-10x-ece2c17.tar.gz` |
| `combined-v0.3.4-v0.3.5` @ 1c074d6 | merge of the two | = v0.3.6 | see v0.3.6 |
| `hymap2-units` @ 6673fbe | v0.3.3 (rebased; old tip `hymap2-units-stacked-20261215`) | `LISJAX_HYMAP2_RUNOFF=lis-amount` reproduces LIS 7.8's runoff units for Noah-MP 5.0 + HYMAP2 (900x too large in LIS); default unchanged; HYMAP2 report; draft note for the LIS developers (**not sent**). CONUS 2 days: Streamflow p99 4.46 m3/s on a range of 5.6e6; JAX 129 s against Fortran 3,357 s. Textually merges cleanly with v0.3.6, not built or tested together | `...candidate-hymap2-units-6673fbe.tar.gz` |
| `expand-noahmp50-depth` @ 4dabe16 | `main` (v0.3.2 code, not v0.3.3) | evidence only: reference pin, restart check, 56-dump replay matrix with wrong-option tests, inventory P to T (T 55.0%, P 10.0%, N 35.0% of 200 files), 11 new regression cases, compare tools. Merging into v0.3.6 conflicts only in `tools/inventory/port_inventory.py` | `...candidate-depth-evidence-4dabe16.tar.gz` |

## History of the 2026-12-15 tags
Four tags were created at the owner's instruction and deleted the same day, because their numbers did not follow ancestry: `v0.3.4-lis-after-handoff2` (= `fortran-modules`), `v0.3.5-lis-after-handoff3` (= `perf-10x`), `v0.3.7-lis-after-handoff5` (= `hymap2-units`), `v0.3.8-lis-after-handoff6` (= `expand-noahmp50-depth`). Their messages are in `deliver/candidates/TAGS_DELETED_20261215.md`; their commits are on the branches above. The v0.3.6 tag message and the branch name `combined-v0.3.4-v0.3.5` still refer to v0.3.4 and v0.3.5 as its components.
If `hymap2-units` or the evidence branch is tagged later, rebase it onto v0.3.6 first so the number reflects what it contains.

## Not in any tag
Assimilation, parameter estimation, irrigation closed loop, groundwater MMF (runoff 5), the four option modules the replay cannot discriminate (Koren99, Green-Ampt, Smith-Parlange, sprinkler), a second person reproducing the results, and review of the physics by a Noah-MP scientist.
