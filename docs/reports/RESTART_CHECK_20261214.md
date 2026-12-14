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

## What this does not show

1. **Day 2 is looser than day 1 and the cause is not established.** Differences are quiet until about 11:00 UTC (Qh p99 about 2.5e-3 W/m², like day 1), then grow once 12 snow tiles melt; 14 of 616 tiles ever differ by more than 1 W/m² in Qh, the largest 6.2 W/m² on one tile at 18:00. This resembles the snow-melt and freeze-thaw sensitivity seen before, but whether it is rounding amplified by a threshold (a one-ulp perturbation test, gate G4) or a real branch difference in JAX has not been tested. The Fortran from the JAX restart (F_J, Qh p99 1.6e-2) is 19 times closer to the Fortran than JAX is, so the difference is not only the day-1 state difference being amplified. A replay of the hooked build's call dump for 2017-02-02 11:00 to 19:00 would separate the two.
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
