# Discrimination replays of the Fortran campaign (15-16 Dec 2026)

Recipe: `tools/fortran/discrim_campaign.sh` (hooked LIS 7.8, SGP, one core, 12 runs, each dumping every Noah-MP call), then `tools/replay/replay_mutate.py <dump> key=value` replays the dump with the recorded option and with a different one. Tables: `discrimination_replay_20261216/<dump>__<option>.txt`.

| Option | Dumps | Right option | Wrong option | Verdict |
|---|---|---|---|---|
| frz 1 (NY06) vs 2 (Koren99), hard freeze 2-4 Jan 2018 | W_frz1, W_frz2 (118,272 calls each) | STC p99 0, SMH2O p99 3e-8 .. 3e-8 | STC p99 8.7 K (W_frz1 replayed as 2) and 2.6 K (W_frz2 replayed as 1); SMH2O p99 0.052 and 0.016 | **discriminates; Koren99 P to T** |
| infdv 1/2/3 (runoff 8, storm 20 May 2017, up to 53 mm/h) | R_inf1-3 | all 8 tables byte-identical | byte-identical | **does not discriminate**; Green-Ampt and Smith-Parlange stay P |
| irrm 0-3 (trigger 1) | I_irm0-3 | see below | see below | LIS 7.8 does not irrigate; see `IRRIGATION_LIS_LANDUSE_20261216.md` |

Irrigation: in the Fortran dumps IRWAT*/IRNUM*/IRRSPLH are 0 everywhere. With the option as recorded the port irrigates (IRRSPLH p99 1.5e5 W/m2) and fails; with `LISJAX_IRR_LIS_LANDUSE=1` (blank land-use name, as LIS 7.8 behaves) it agrees (IRRSPLH 0, SMC p99 0). The earlier "micro irrigation T" rested on dumps in which no irrigation ran; it is re-examined against a LIS build patched to set `LLANDUSE` (follow-up in the irrigation report).

Not shown: the replays use a one-core login-node run; relative errors on fields whose Fortran range is zero are not meaningful and are not used.
