"""PASS/FAIL check of a JAX run against Fortran LIS history files (the shipped example: examples/sgp_5d).

    lisf-noahmp-jax-check examples/sgp_5d/reference examples/sgp_5d/out

Limits fixed 2026-11-11, before the test existed in CI: 10 x the p99 error measured on the first run (rounded up to one digit); the forcing fields
must be identical. The same limits are used by tests/test_example_sgp.py. Exit status 0 = PASS, 1 = FAIL."""
import glob, os, sys
import numpy as np
import netCDF4 as nc

LIMITS = dict(Swnet_inst=2e-3, Lwnet_inst=3.0, Qle_inst=0.2, Qh_inst=20.0, Qg_inst=20.0, Evap_inst=5e-8, SWE_inst=4e-5, SnowDepth_inst=6e-7,
              SoilMoist_inst=2e-5, SoilTemp_inst=0.2, SmLiqFrac_inst=2e-3, CanopInt_inst=2e-5, Snowcover_inst=8e-6,
              Tair_f_inst=0.0, Qair_f_inst=0.0, Psurf_f_inst=0.0, SWdown_f_inst=0.0, LWdown_f_inst=0.0)
# Added 2026-12-14 (v0.3.3, when the port began writing every variable the output table selects), by the same rule: 10 x p99 rounded up to one digit,
# taking the larger p99 of the two platforms the example must pass on, the CPU (float32) and an A100 (the first version, set from the CPU alone, failed
# Qsb and TWS on the A100). Rainf, Snowf and SnowTProf have p99 = 0 on both, so their limit is 10 x the CPU maximum error instead; Rainf_f, Greenness
# and Landcover are identical by design (limit 0).
LIMITS.update(Albedo_inst=3e-5, AvgGrndT_inst=0.8, BareSoilT_inst=0.9, ECanop_inst=9e-10, ESoil_inst=3e-6, Emiss_f_inst=6e-7, LAI_inst=3e-7,
              Qs_inst=2e-12, Qsb_inst=1e-7, RadT_inst=0.8, SAI_inst=3e-7, SubSnow_inst=5e-10, TVeg_inst=7e-10, TWS_inst=6e-2,
              VegCanopT_inst=0.5, VegT2m_inst=0.7, VegT_inst=0.5, Wind_f_inst=5e-6, Rainf_f_inst=0.0, Greenness_inst=0.0, Landcover_inst=0.0,
              Rainf_inst=8e-10, Snowf_inst=8e-10, SnowTProf_inst=2e-2)


def check(ref_dir, new_dir, expect_files=None):
    """Returns (ok, text). p99 absolute error per variable against LIMITS, NaN only in the new run, then the sanity checks (NaN/Inf, range, energy)."""
    ref = sorted(glob.glob(os.path.join(ref_dir, "SURFACEMODEL", "*", "LIS_HIST_*.nc")))
    if not ref or (expect_files and len(ref) != expect_files):
        return False, f"FAIL: found {len(ref)} reference history files in {ref_dir}"
    errs = {k: [] for k in LIMITS}; nan_new = {k: 0 for k in LIMITS}
    for f in ref:
        g = os.path.join(new_dir, os.path.relpath(f, ref_dir))
        if not os.path.exists(g):
            return False, f"FAIL: missing output file {g} (the run did not finish?)"
        with nc.Dataset(f) as A, nc.Dataset(g) as B:
            for k in LIMITS:
                x = np.ma.filled(A[k][:].astype(float), np.nan); y = np.ma.filled(B[k][:].astype(float), np.nan)
                nan_new[k] += int((np.isnan(y) & ~np.isnan(x)).sum())
                e = np.abs(x - y).ravel(); errs[k].append(e[np.isfinite(e)])
    ok = True; lines = [f"{len(ref)} history files; p99 |JAX - Fortran| against the limit", f"{'variable':16s} {'p99':>10s} {'limit':>10s}  result"]
    for k, lim in LIMITS.items():
        e = np.concatenate(errs[k]); p99 = np.percentile(e, 99) if e.size else np.nan
        good = e.size > 0 and p99 <= lim and nan_new[k] == 0; ok &= good
        lines.append(f"{k:16s} {p99:10.2e} {lim:10.1e}  {'PASS' if good else 'FAIL' + (' (NaN only in new run)' if nan_new[k] else '')}")
    from lisf_noahmp_jax.driver import sanity
    s_ok, s_txt = sanity.report(ref_dir, new_dir); ok &= bool(s_ok)
    lines += ["", s_txt, "", "RESULT: " + ("PASS" if ok else "FAIL")]
    return ok, "\n".join(lines)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ok, txt = check(sys.argv[1], sys.argv[2]); print(txt); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
