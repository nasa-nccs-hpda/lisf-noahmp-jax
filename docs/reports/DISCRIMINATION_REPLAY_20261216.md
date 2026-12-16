# Discrimination replays of the Fortran campaign (15-16 Dec 2026)

Recipe: `tools/fortran/discrim_campaign.sh` (hooked LIS 7.8, SGP, one core, 12 runs, each dumping every Noah-MP call), then `tools/replay/replay_mutate.py <dump> key=value` replays the dump with the recorded option and with a different one. Tables: `discrimination_replay_20261216/<dump>__<option>.txt`.

| Option | Dumps | Right option | Wrong option | Verdict |
|---|---|---|---|---|
| frz 1 (NY06) vs 2 (Koren99), hard freeze 2-4 Jan 2018 | W_frz1, W_frz2 (118,272 calls each) | STC p99 0, SMH2O p99 3e-8 .. 3e-8 | STC p99 8.7 K (W_frz1 replayed as 2) and 2.6 K (W_frz2 replayed as 1); SMH2O p99 0.052 and 0.016 | **discriminates; Koren99 P to T** |
| infdv 1/2/3 (runoff 8, storm 20 May 2017, up to 53 mm/h) | R_inf1-3 | all 8 tables byte-identical | byte-identical | **does not discriminate**; Green-Ampt and Smith-Parlange stay P |
| irrm 0-3 (trigger 1) | I_irm0-3 | see below | see below | LIS 7.8 does not irrigate; see `IRRIGATION_LIS_LANDUSE_20261216.md` |

Irrigation: in the Fortran dumps IRWAT*/IRNUM*/IRRSPLH are 0 everywhere. With the option as recorded the port irrigates (IRRSPLH p99 1.5e5 W/m2) and fails; with `LISJAX_IRR_LIS_LANDUSE=1` (blank land-use name, as LIS 7.8 behaves) it agrees (IRRSPLH 0, SMC p99 0). The earlier "micro irrigation T" rested on dumps in which no irrigation ran; it is re-examined against a LIS build patched to set `LLANDUSE` (follow-up in the irrigation report).

Not shown: the replays use a one-core login-node run; relative errors on fields whose Fortran range is zero are not meaningful and are not used.

## Update 16 Dec: infiltration stress test
`tools/fortran/infil_stress_campaign.sh` (patched build `lisf_build_irr`, `LISJAX_PRCP_SCALE=4`, from the R_spin restart, 19-21 May 2017). Tables `discrimination_replay_20261216/stress_S_inf<dump>__infdv=<replayed as>.txt`.
| dump (recorded infdv) | replayed as 1 / 2 / 3: SMC p99.9 |
|---|---|
| S_inf1 (Philip) | 8.0e-5 / 2.5e-4 / 2.4e-4 |
| S_inf2 (Green-Ampt) | 3.7e-4 / **3.9e-7** / 6.4e-7 |
| S_inf3 (Smith-Parlange) | 3.7e-4 / 5.8e-7 / **3.9e-7** |
Philip is separated from the other two by about 1000x; Green-Ampt from Smith-Parlange by about 1.5x. In every replay, including the right option and Philip, RUNSF p99.9 is 0.9-2.2e-3 (range 0.05, 16% of calls not bitwise) and SMC max is 0.05: a residual of the dynamic VIC runoff under extreme rain that does not depend on the option. Not resolved; the Fortran evaluates the saturation-excess helper with a never-initialised depth in two branches (see the comment in `RunoffSurfaceDynamicVic`).
Irrigation (patched build): see `IRRIGATION_LIS_LANDUSE_20261216.md`.

## Update 16 Dec: is the never-initialised `DepthYTmp` the cause of the runoff residual? Tested: not by itself
`RunoffSurfaceDynamicVic` passes `DepthYTmp` to `RunoffSatExcessDynamicVic` before assigning it (source line 157, branch `InfilSfcMax*TimeStep < WaterInSoilSfc`); the port takes it as 0. `tools/replay/dvic_yundef_probe.py` and the env var `LISJAX_DVIC_YUNDEF` (default 0, output unchanged) replay the call with other values. Dump `S_inf1` (Philip), 3,000 sampled calls (seed 2):
- Only **2 of 3,000** calls differ in RUNSF by more than 1e-7 (diff 3.8e-3 and 2.8e-3 on Fortran values 2.39e-2 and 1.63e-2; both heavy rain, PRCP 3.2e-2 and 2.1e-2 on wet soil). The earlier "16% of calls" is a count at a much tighter tolerance and is dominated by float noise (the next differences are 4e-8).
- Both calls **do depend on the undefined depth**: RUNSF is a step function of it (different iteration branches are chosen), with steps between 0.006 and 0.012 m and again near 0.02 to 0.025 m.
- **No value reproduces the Fortran.** Scanned 0, 1e-4 to 0.2 m (12 to 14 values): the best error is 7.2e-4 (call 1) at 0.012 to 0.015 m and 2.8e-3 (call 2) at 0 to 0.006 m, i.e. the two calls prefer different values and neither gets to zero. A leftover value from an earlier call would lie in this range (it is a depth below the water input, a few cm at most).
- Conclusion: the uninitialised read is real and does make the port's answer on these calls arbitrary, but a constant substitute does not explain the Fortran result. Not excluded: stack garbage outside 0 to 0.2 m, or a second difference in the iteration logic. Not tested: 2 calls only, one dump (S_inf1); S_inf2 and S_inf3 not run; the scan used 12 values, so a narrow window between them is possible.

### Same probe on the Green-Ampt and Smith-Parlange dumps (16 Dec, same 3,000 sampled calls, seed 2)
| Dump | Calls with RUNSF diff > 1e-7 | The one call | Diff at undefined depth 0 (Fortran RUNSF 2.5e-2) | At 0.03 to 0.1 m |
|---|---|---|---|---|
| `S_inf2` (Green-Ampt) | 1 of 3,000 | record 1605 (the heavy-rain call that is also the worst one in `S_inf1`) | 1.12e-3 | 1.38e-3 |
| `S_inf3` (Smith-Parlange) | 1 of 3,000 | record 1605 | 1.54e-3 | 1.43e-3 |
Everything else differs by 5e-8 or less. The output of this call moves a little with the undefined depth (1.12e-3 to 1.38e-3; 1.54e-3 to 1.43e-3) and no tested value reproduces the Fortran. Same conclusion as for Philip: the uninitialised `DepthYTmp` is involved in the single outlier but a constant value does not explain it. Only 7 coarse depths (0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1 m) were tried here, not the finer scan used on `S_inf1`; one call per dump. The residual is therefore one heavy-rain call out of 3,000 under every option, not a 16% effect.
