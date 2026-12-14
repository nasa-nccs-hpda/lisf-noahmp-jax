# Noah-MP 5.0 restart check against the stock Fortran LIS (SGP, 2 days)

Written 2026-12-14 by a Claude Code session for G. Tamkin. Status: DRAFT, author-run, one small case. Not reviewed by a LIS scientist. Reference: the stock build in `docs/REFERENCE_PIN.md` (section 3a), sha256 `f5254ab4a7dfe7407a25ee9e0cb252720cbd6d59219839d6177d09500fc7ee49`. Scripts, configs and logs: `projects/LISF/deliver/discover_evidence_20261130/restart_20261214/` (outside this repository).

## Case

Noah-MP 5.0, Southern Great Plains test domain (616 tiles), NLDAS-2 forcing, default option block, coldstart 2017-02-01 00:00, history every hour. The case is the pinned `mp50v_sgp_base` configuration with only the output interval changed (6 hr to 1 hr) and the run dates and restart keys set per run.

| Run | Model | What it does |
|---|---|---|
| F_C | Fortran | straight, Feb 1 to Feb 3, restarts written each day |
| F_A | Fortran | Feb 1 to Feb 2, restart written at Feb 2 00:00 |
| F_B | Fortran | restart from F_A's restart, Feb 2 to Feb 3 |
| J_C | JAX | straight, Feb 1 to Feb 3 |
| J_A | JAX | Feb 1 to Feb 2, restart written at Feb 2 00:00 |
| J_B | JAX | restart from J_A's restart, Feb 2 to Feb 3 |
| J_F | JAX | restart from the **Fortran** restart (F_A), Feb 2 to Feb 3 |
| F_J | Fortran | restart from the **JAX** restart (J_A), Feb 2 to Feb 3 |

## Results

Comparison tools: `tools/compare/h5_bitwise_compare.py` (raw bytes of every variable, with a positive control) and `lisf_noahmp_jax.driver.compare_hist` (p99 and max of the absolute difference). Day 2 means the 24 hourly files from 2017-02-02 01:00 to 02-03 00:00.

| # | Check | Result |
|---|---|---|
| 1 | Fortran split vs straight: restart at Feb 2 00:00 (F_A vs F_C), 60 variables | bitwise identical |
| 2 | Fortran split vs straight: day-2 history and the Feb 3 restart (F_B vs F_C) | bitwise identical, 0 of 25 files differ; control differs in 32 variables |
| 3 | JAX split vs straight: day-2 history and the Feb 3 restart (J_B vs J_C) | bitwise identical, 0 of 25 files differ; control differs in 36 of 55 variables |
| 4 | JAX reads the Fortran restart (J_F vs F_B) | same agreement as JAX straight (row 5, below) |
| 5 | JAX straight vs Fortran, no restart read (J_C vs F_B) | the baseline for rows 4 and 6 |
| 6 | Fortran reads the JAX restart (F_J vs F_B) | runs; differences below are smaller than the JAX-versus-Fortran baseline |

Day-2 differences, p99 / max (absolute, history units; Qh, Qle, Qg in W/m², SoilTemp in K):

| Variable | J_C vs Fortran (baseline) | J_F vs Fortran (JAX from Fortran restart) | F_J vs Fortran (Fortran from JAX restart) |
|---|---|---|---|
| Qle | 1.34e-02 / 0.57 | 1.26e-02 / 0.57 | 9.53e-04 / 0.088 |
| Qh | 3.04e-01 / 6.21 | 2.95e-01 / 6.21 | 1.57e-02 / 2.98 |
| Qg | 3.86e-01 / 7.86 | 3.68e-01 / 7.86 | 2.14e-02 / 3.95 |
| SoilMoist | 8.20e-07 / 4.92e-06 | 8.05e-07 / 4.92e-06 | 2.24e-07 / 4.53e-06 |
| SoilTemp | 3.50e-03 / 0.91 | 3.00e-03 / 0.91 | 6.10e-05 / 0.38 |
| SWE | 1.31e-10 / 1.75e-07 | 1.02e-10 / 1.75e-07 | 5.82e-11 / 3.30e-08 |

Day 1 (JAX vs stock Fortran, 24 files): Qle p99 8.96e-05, Qh 2.38e-03, SoilTemp 3.05e-05, SoilMoist 1.04e-07, SWE 0.

## What this shows

- The JAX restart writer and reader are exact in the sense that matters for restarts: a split run is bit-identical to a straight run (row 3), as the Fortran's is (rows 1 and 2).
- Reading the Fortran's restart does not change JAX's agreement with the Fortran (row 4 matches the baseline), so the JAX reader loses no state that matters on this case.
- The Fortran reads the JAX-written restart and runs (row 6).
- The remaining JAX-versus-Fortran difference on day 2 is **not caused by restarts**: JAX started from coldstart (J_C) and JAX started from the Fortran's exact state (J_F) differ from the Fortran by the same amount.

## Melt-hour replay (one step from the exact Fortran state)

Run: the hooked build (`LIS_mp50_dump`, sha256 `4fa47b0b…`) from the same Fortran restart as F_B, 2017-02-02 to 02-03 (run H_B; its history is bit-identical to F_B, 0 of 25 files differ). The dump holds each `NOAHMP_SFLX` call's input and output: 59,136 records (time step 900 s, 96 steps x 616 tiles). `tools/replay/replay_mp50.py` feeds every call's Fortran input state through the JAX physics and compares the output. All options are the default block.

- All 59,136 calls: per-call differences are float32-level for every output field. Largest single-call differences: FSH 0.119 W/m², SSOIL 0.10, SHG 0.16, GHV 0.15 W/m² (all on records without snow), STC 4.6e-4 K, SMC 1.6e-7, SWE 1.2e-10.
- The 821 records with snow on the ground before the call (`tools/replay` `melt_replay.py`): FSH p99 1.1e-3, max 3.8e-2 W/m²; SSOIL max 4.1e-3; GHV max 1.0e-2; STC max 3.1e-5 K; SWE max 1.2e-10; SNDPTH max 2.9e-11. Not larger than the non-snow records.

Reading: from the Fortran's exact state, one JAX step does not produce differences of the size seen in the closed loop (Qh up to 6.2 W/m² on one tile), neither on snow nor on non-snow records. So the day-2 growth is not a single-step branch error visible in this dump. It is consistent with small per-step differences being amplified over the melt hours on a few tiles. **Not shown:** the trajectory of the worst tile through the melt hours, and a one-ulp perturbation run of JAX against the Fortran, which would say whether the same growth occurs from a rounding-sized change alone. The replay covers one day and the default options.

## One-ulp test (gate G4, day 2)

JAX from the Fortran's exact Feb 2 restart (as J_F), with the restart state changed by one float32 step (`np.nextafter`) on every tile: **pA** soil temperature (TSLB) up; **pB** soil moisture and liquid water (SMC, SH2O) up; **pC** TSLB, SMC and SH2O each up or down at random (seed 20261214). Script: `deliver/discover_evidence_20261130/restart_20261214/ulp_run.py`. Each run is compared with the unperturbed J_F (day 2).

| Variable (p99 / max) | JAX vs Fortran (J_F vs F_B) | pA vs J_F | pB vs J_F | pC vs J_F |
|---|---|---|---|---|
| Qh, W/m² | 2.95e-01 / 6.21 | 1.57e-01 / 6.25 | 5.97e-04 / 1.15 | 1.47e-01 / 6.21 |
| Qle, W/m² | 1.26e-02 / 0.57 | 7.01e-03 / 0.23 | 6.71e-05 / 0.061 | 7.38e-03 / 0.53 |
| Qg, W/m² | 3.68e-01 / 7.86 | 2.00e-01 / 7.93 | 3.90e-04 / 1.39 | 1.92e-01 / 7.84 |
| SoilTemp, K | 3.00e-03 / 0.91 | 1.22e-03 / 0.58 | 0 / 0.15 | 1.24e-03 / 0.87 |
| SoilMoist | 8.05e-07 / 4.92e-06 | 1.34e-07 / 6.75e-06 | 2.09e-07 / 3.38e-06 | 2.53e-07 / 6.75e-06 |
| Tiles with \|dQh\| > 1 W/m² | 15 | 10 (4 shared with the 15) | 1 (1 shared) | 11 (7 shared) |

Reading:
- A one-ulp change to soil temperature alone reproduces the **maximum** (Qh 6.2 to 6.3 W/m² on single tiles). Soil moisture and liquid water are not the sensitive state (pB).
- The **p99** of the perturbation is about half of the port-versus-reference p99 (Qh 0.15 to 0.16 against 0.295, a ratio of 1.9 to 2.0). The G4 rule (`PORT_ASSURANCE.md`: port-versus-reference p99 not larger than perturbation-versus-reference p99) is therefore **not strictly met** by this perturbation.
- The worst tiles overlap only partly (4 and 7 of 15).
- So the large single-tile differences are the size rounding alone produces at melt. A remaining factor of about 2 in p99 is not shown to be noise; a small real difference in the snow or melt path cannot be ruled out. A stronger perturbation (more state variables, forcing, several seeds) would give a better noise floor.

## What this does not show

1. **Day 2 is looser than day 1; the replay and the one-ulp test narrow the cause but do not close it.** Differences are quiet until about 11:00 UTC (Qh p99 about 2.5e-3 W/m²), then grow once 12 snow tiles melt; 15 of 616 tiles exceed 1 W/m² in Qh (worst 6.2 W/m²). See "Melt-hour replay" and "One-ulp test".
2. Scope: one two-day winter case, 616 tiles, default options, coldstart without snow, no routing, no irrigation, no ensembles. Not run: R's CONUS case, restarts written mid-month by the interval key, restarts with irrigation or crop state.
3. Authorship: all runs by the author of the port. No independent reproduction.

## Run times (same case, same day)

JAX CPU ran on the session host `forest204` (multi-threaded). The Fortran stock binary ran serially on one core of the Discover login node `discover34`. Hardware is not matched. JAX includes a first-chunk compile of about 33 s (J_C: `chunk_device_s` first entry 32.85 s in the SGP day-1 run); the Fortran has no compile.

| Pair | Fortran stock | JAX CPU | JAX vs Fortran |
|---|---|---|---|
| 2 days, straight (F_C, J_C) | 23.54 s | 40.91 s | +74% (slower) |
| Day 1 (F_A, J_A) | 11.17 s | 38.09 s | +241% |
| Day 2 from restart (F_B, J_B) | 10.57 s | 39.54 s | +274% |
| Day 2 from Fortran restart (F_B, J_F) | 10.57 s | 41.78 s | +295% |

Delta is (JAX - Fortran) / Fortran. These are single runs on a 616-tile case; they say nothing about R's 76,180-tile case, where the Fortran serial time is hours.
