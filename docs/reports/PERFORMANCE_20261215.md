# Performance of the developer's experiment, branch `perf-10x` (2026-12-15)

DRAFT. Written by a Claude Code session for G. Tamkin; not reviewed by anyone else. Branch `perf-10x`, from the tag `v0.3.3-lis-after-handoff1`; no tag, not merged, not in any tarball.
Every timing is one run on one A100 40 GB node of Discover (16 CPUs, `-C rome`) unless a count is given; run-to-run spread is stated where it was measured.

## Case and baselines

The developer's NLDAS-2 / Noah-MP 5.0 experiment: 76,180 tiles, 30-minute step, hourly history (45 variables), 1 Oct to 1 Dec 2008 (61 days, 1,464 history files, 31 GB). GRIB forcing.

| Run | Time | Against Fortran (1,350 s) | Against v0.3.3 cold (373 s) |
|---|---|---|---|
| Fortran LIS, 60 ranks (to 30 Nov; `docs/USER_MANUAL.md` section 6) | 1,350 s | | |
| JAX v0.3.3, first run, no caches (job 59720491) | 373 s | -72.4% | |
| JAX v0.3.2, later runs with the XLA cache (manual, 3 runs) | 192 to 218 s | -84.0% to -85.8% | -48.5% to -43.7% |
| **JAX `perf-10x`, first run, all caches empty** (job 59730243, output to node memory) | **184.9 s** | -86.3% | **-50.4% (2.0x)** |
| **JAX `perf-10x`, caches filled** (3 runs, output to node memory: 31.2, 31.2, 33.5 s) | **32.0 s (mean)** | **-97.6%** | **-91.4% (11.7x)** |
| **JAX `perf-10x`, caches filled, history written to the file system** (2 runs: 33.5 s, job 59730238; 33.0 s, job 59730339) | **33.3 s (mean)** | **-97.5%** | **-91.1% (11.2x)** |

"Caches filled" means three optional caches, all keyed so a changed code, option, grid, GPU or software version makes a new entry (section 3): the XLA compilation cache (already in v0.3.2), a serialized-executable cache of the compiled chunk, and a per-day forcing cache. The first run fills them.
The 10x target (373 s to 37 s) is met **only with filled caches**. A first run is 2.0x, because 130 s of its 185 s is the one-time compile (section 4).

## What was changed (all in `src/lisf_noahmp_jax/driver/`, none in the physics)

| Change | Where | Why it helps |
|---|---|---|
| Forcing of the next chunks built in background threads; host to device copy done there | `run_mp.py` | the main loop no longer waits for numpy work |
| Dedicated NLDAS-2 read-ahead thread (no lock held during file reads) | `forcing.py` | compute threads were stalled behind the read lock (lock wait 80 to 298 s summed over threads, now 0.5 s) |
| Time-zone map and zenith angles of hourly interval ends computed once | `forcing.py` | same function on the same inputs, fewer calls |
| One batched device to host transfer of only the windows the output table reads, after the next chunk is dispatched | `run_mp.py`, `output_table.py` | 73,200 small copies per 240 chunks become 240 |
| Table assembly builds only the windows asked for; done in a small thread pool | `output_table.py`, `run_mp.py` | the old code built all five and picked one |
| Writers: several processes, arrays handed over in shared memory (not pickled), grid scatter with one flat index | `asyncout.py`, `run_mp.py` | 22 MB per file through one feeder thread was the limit; scatter 77.5 ms to 20.9 ms per file |
| Serialized executable of the compiled chunk (`LISJAX_EXEC_CACHE`) | `exec_cache.py` | skips the 20 s Python trace and the compile: load 1.6 s |
| Per-day forcing cache (`LISJAX_FORCING_CACHE`) | `forcing.py` | GRIB decoding (about 0.4 s per hourly file, CPU-bound over all 16 CPUs) skipped |

Defaults: the executable cache and the forcing cache are **off** unless their environment variable names a directory; everything else is on.

## How the time came down (one run each)

Ten days of the case, warm XLA cache, history to disk, one A100, 16 CPUs: v0.3.3 baseline 69.5 s (two runs: 69.0, 69.5), +threads, batched copies, lazy assembly, 4 writers 47.5 s, +executable cache 23.0 s, +packed fetch 18.2 s, with the forcing cache and the later changes 9.6 s (job 59730171).
Full case, history to node memory: 81.0 s (executable cache, 16 readers) -> 62.5 s (flat-index scatter, output thread) -> 52.3 s (read-ahead thread) -> 48.2 s (shared-memory writers) -> 44.6 s (threaded assembly) -> 31.2 s (forcing cache).
After the last step the GPU is busy 28 s of 31 s wall at a mean of 35% SM utilization, so the next limit is the host Python process (the GIL), not the GPU.

## Agreement

Output is **bit-identical** to the v0.3.3 code on the same case: `tools/compare/h5_bitwise_compare.py` (raw bytes of every variable, positive control passes) on the 10-day case, 241 files, 60 variables per file, 0 files with any variable differing, for the code after the executable cache (job 59727332 and others), the packed fetch, the threaded assembly (job 59729937), the first forcing cache fill and the later run reading the cache (job 59730171), and the executable-cache save run (job 59730106). Only scheduling and I/O changed; the compiled chunk program is the same executable.
Regression gates on the final tree (`9892240`+docs, Discover): the repository example passes on an A100 (job 59730176) and the full test suite passes on CPU, **54 passed** in 628.7 s (job 59730177; v0.3.3: 50 passed in 627 s; the 4 new tests are the forcing and writer tests below).
Unit tests added (`tests/test_forcing_speedups.py`): cached time zones and zenith angles bitwise over two days including the day wrap; the read-ahead reader with a worker pool, called from four threads out of order, equal to the serial read, with and without the forcing cache; the shared-memory writer equal to a direct write, also called from six threads.
Not re-run on the full 61-day case: the byte comparison (the 61-day output was written but the comparison reference is the 10-day v0.3.3 output). The full-case outputs were not compared against a 61-day v0.3.3 reference.

## Limits and what is not claimed

- A first run is 185 s (2.0x), not 37 s: XLA compile 130 s. It is paid once per (code, grid, option, GPU, software version); a shared cache directory on Discover would let everyone use one run's compile.
- The caches are keyed on the code, shapes, constants and device kind; the forcing cache additionally assumes the forcing files are unchanged (it keys on the path, variable list and tile map, not on file contents).
- A third file-system run (job 59730239) failed when the account's file quota ran out (310,000 hard limit) and is not counted; the output of the file-system runs was removed after the comparisons.
- Single runs on shared nodes: the three warm full runs differ by 2.3 s (31.2 to 33.5 s), runs on other days or nodes were up to 10 s slower in set-up. No claim about other nodes, CPUs counts (one run with 32 CPUs was slower in an earlier version of the code and was not repeated) or GPUs.
- The execution is 31 s on 16 CPUs of a node used by other jobs; the reduction against the Fortran (60 ranks) is for the same case, the Fortran period ends one day earlier (30 Nov).
- HYMAP2 routing and soil-moisture assimilation take the synchronous path and were not changed; their speed was not measured here.

## Reproduce

`scripts/discover/bench_rcase.sbatch` (options in its header: `SRC`, `CACHE_DIR`, `EXEC_CACHE`, `FCACHE`, `OUT_SHM`, `FT`, `WP`, `END_M`, `END_D`). Logs: `deliver/discover_evidence_20261130/perf_20261215/`.
