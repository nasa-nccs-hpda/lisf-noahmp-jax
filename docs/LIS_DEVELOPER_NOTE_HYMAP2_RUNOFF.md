# Proposed change for LIS developers: runoff units handed from Noah-MP 5.0 to HYMAP2

Status: DRAFT, written 2026-12-15 by a Claude Code session for G. Tamkin. **Not sent to anyone.** The patch below is **not compiled or run**; the evidence is for the unpatched stock LIS 7.8.
Owner decision (2026-12-15): the port keeps the physically consistent rate as its default; this note records the change LIS would need, instead of the port copying LIS.

## Where
`lis/surfacemodels/land/noahmp.5.0/routing/noahmp50_getrunoffs_hymap2.F90`, LISF `95ae9791a`, lines 83-85:

```fortran
  do t=1, LIS_rc%npatch(n,LIS_rc%lsm_index)  !units?
     runoff1(t) = NoahMP50_struc(n)%noahmp50(t)%runsf
     runoff2(t) = NoahMP50_struc(n)%noahmp50(t)%runsb
```

## What is wrong (as far as I can tell)
- `runsf` and `runsb` of Noah-MP 5.0 are amounts per land time step (kg m-2). `NoahMP50_main.F90` (lines 996-1021) writes the history variables Qs and Qsb as `runsf/ts` and `runsb/ts` (kg m-2 s-1) or as the amount itself, by the output table's units.
- HYMAP2 takes a rate (kg m-2 s-1). The comment `!units?` shows the author was unsure.
- Effect on the CONUS 2-day run (land step 900 s): the runoff entering the river network is larger by the land time step, **exactly 900.0 times** in `RunoffStor_inst`, and 3,000 to 5,000 times in total streamflow (routing is nonlinear).
- Noah-MP 4.0.1 hands over a rate, so this is specific to 5.0 (to the extent I read the 4.0.1 file; I did not run 4.0.1 here).

## Proposed change
```fortran
  do t=1, LIS_rc%npatch(n,LIS_rc%lsm_index)
     runoff1(t) = NoahMP50_struc(n)%noahmp50(t)%runsf / NoahMP50_struc(n)%ts   ! kg m-2 s-1
     runoff2(t) = NoahMP50_struc(n)%noahmp50(t)%runsb / NoahMP50_struc(n)%ts
```
`ts` is the divisor LIS itself uses for Qs and Qsb, so the same quantity is used.

## Evidence
- Stock-equivalent Fortran run (hooked build, bit-identical to stock on the land side, `docs/REFERENCE_PIN.md`), Noah-MP 5.0 + HYMAP2, CONUS, 2 days: `docs/reports/HYMAP2_NOAHMP50_20261215.md`.
- JAX port handing over the rate: Fortran `RunoffStor_inst` = 900.0 x JAX in all 8 routing files.
- JAX port with `LISJAX_HYMAP2_RUNOFF=lis-amount` (reproduces the unpatched LIS): agreement with the Fortran, Streamflow p99 4.5 m3/s on a range of 5.6e6.
  So the difference between the two is explained by the units alone.

## What I have not done
- Compile or run the patch (to confirm the patched Fortran then agrees with the port's default rate). This is the check that would close the question; it needs a rebuild and a ~55 min serial run on Discover.
- Check Noah-MP 3.6 / 4.0.1 / other LSMs' hand-off files beyond what is stated above.
- Establish whether upstream intends the amount (a deliberate calibration of HYMAP2 to it). If HYMAP2 parameters were tuned against the amount, changing it would change published results.
