# Restart and routing: what the evidence supports for P to T (2026-12-16)

Written by a Claude Code session for G. Tamkin. Status: DRAFT, a summary of two existing author-run reports; nothing was rerun. The owner then decided (2026-12-16) to move both rows from P to T; `PORT_INVENTORY.md` now shows them as T with the caveats of this report. The text below is the evidence as it stood when the decision was taken.

## 1. Restart files (`NoahMP50_readrst.F90`, `NoahMP50_writerst.F90`; 2 files, 1,753 lines)
Source: `docs/reports/RESTART_CHECK_20261214.md` (this branch). Stock Fortran LIS reference (`REFERENCE_PIN.md`), SGP, 616 tiles, 2 days, default options, hourly history.

| Check | Result |
|---|---|
| Fortran split run vs straight run (restart, day-2 history, Feb 3 restart) | bitwise identical, 0 of 25 files differ (positive control differs) |
| JAX split run vs straight run | bitwise identical, 0 of 25 files differ (positive control differs) |
| JAX reads the **Fortran** restart | agreement with the Fortran unchanged from the straight JAX run (Qh p99 0.295 against 0.304 W/m2) |
| Fortran reads the **JAX-written** restart | runs; differences smaller than the JAX-versus-Fortran baseline (Qh p99 1.6e-2 W/m2) |

What it supports: the JAX writer and reader lose no state that matters on this case, in both directions, and the Fortran accepts the JAX file.
What it does not: one two-day winter case; default options; coldstart without snow; no irrigation or crop state; no restart written mid-month by the interval key; not R's CONUS case. The day-2 melt-hour difference seen in that report is not caused by restarts (J from coldstart and J from the Fortran state differ from the Fortran equally). Gate G4 is not strictly met there (p99 about 2x the one-ulp noise), a separate open item.
Gap against the inventory's own definition of T ("compared by replay tests in `tests/`"): these checks are run-level scripts kept outside the repository (`deliver/discover_evidence_20261130/restart_20261214/`), not an automated test. Moving the row to T would rest on the report, not on a test that CI runs; either accept that, or add a small restart round-trip test first.

## 2. HYMAP2 routing hand-off (`routing/`, 5 files, 608 lines)
Source: `docs/reports/HYMAP2_NOAHMP50_20261215.md` (from branch `hymap2-units` 6673fbe, merged into `scope-a-irrigation` on 2026-12-16). CONUS, 76,180 tiles, 2 days, coldstart, kinematic routing with floodplain, 30-minute routing step, first Fortran run of Noah-MP 5.0 with HYMAP2.

| Check | Result |
|---|---|
| JAX handing over the **rate** (default) vs Fortran | does not agree: Fortran `RunoffStor_inst` is exactly 900.0 times the port's; streamflow 3,000 to 5,000 times |
| JAX with `LISJAX_HYMAP2_RUNOFF=lis-amount` vs Fortran | p99 of every routing field 1e-6 to 1e-4 of its range (Streamflow p99 4.45 m3/s on 5.6e6); single cells much larger (Streamflow max 2.2e5 m3/s; floodplain storage 4.5e9) where the floodplain overflows; not attributed to named cells |
| Cause of the 900x | LIS 7.8 passes the Noah-MP 5.0 runoff to the router as an amount per land step (source comment `!units?`); 4.0.1 passes a rate |

What it supports: the port's router reproduces the stock router once the hand-off units are LIS's.
What it does not: the **default** path (rate) is not equal to the Fortran, by your decision of 2026-12-15 (physical rate kept as default); so a T for routing would be "T when run in `lis-amount` mode". One case, two days, kinematic with floodplain, coldstart (rivers empty). Not covered: reservoirs, routing evaporation, other routing schemes, router restarts, longer runs, other seasons. The units question is not reported to the LIS developers (draft note on `hymap2-units`, not sent). `RiverFlowVelocity_inst` is written by the port and not by the Fortran run.
This evidence is on an unmerged branch; moving the row would also need that branch's code and report in the same line of work.

## 3. What each move would do to the counts (200 files, 30,805 lines, D excluded; now 114 T / 16 P / 70 N files, 57.8% T / 11.7% P lines)
| Move | Files T / P | Lines T / P |
|---|---|---|
| neither (now) | 114 / 16 | 57.8% / 11.7% |
| restart only | 116 / 14 | 63.4% / 6.1% |
| routing only | 119 / 11 | 59.7% / 9.8% |
| both | 121 / 9 | 65.4% / 4.1% |

Remaining P after both: the 9 soil-moisture DA files (1,256 lines), which have no Fortran reference (LIS 7.8 has no Noah-MP 5.0 registration for the synthetic observations).

## Recommendation (for the owner to accept or not)
- Restart: the strongest of the two; reasonable to call T with the caveats above, ideally after adding a restart round-trip test so CI backs it.
- Routing: T only in `lis-amount` mode and mark it as such (the `hymap2-units` work is now on this branch).
