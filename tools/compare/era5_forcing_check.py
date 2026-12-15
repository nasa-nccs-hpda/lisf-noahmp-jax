"""Compare the ERA5 forcing of the port with the forcing LIS 7.8 gave Noah-MP (the call dump of the hooked build), tile by tile and step by step.

usage: python era5_forcing_check.py <run dir with jaxdump_mp.* and lis.config> [max_steps]
For every distinct time in the dump the port's ERA5.at() is evaluated on the tiles of the dump (xlat, xlon of the call) and compared with
T_PHY (Tair), SWDOWN, GLW, U_PHY (Wind_E), V_PHY (Wind_N), P8W (PSurf), QV_CURR (Qair = qv/(1+qv)) and RAINBL/dt (Rainf).
QV=q/(1-q) compares the mixing ratio the driver hands Noah-MP (QV_CURR) with the one built from the port's specific humidity.
Reports, per variable, the number of values and how many are bit-identical, the maximum absolute and relative difference."""
import sys, os, datetime as dt
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
import dumpio_mp
from lisf_noahmp_jax.driver import era5
from lisf_noahmp_jax.driver.config import Config

run = sys.argv[1]; maxsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
f32 = np.float32
c = Config(f"{run}/lis.config")
pre, _ = dumpio_mp.load(run)
n = len(pre["xlat"])
t = np.stack([pre[k].astype(int) for k in ("year", "month", "day", "hour", "minute")], 1)
first = np.where((t == t[0]).all(1))[0]                                   # tiles of the first step
ntile = len(first)
assert n % ntile == 0, (n, ntile)
lat, lon = pre["xlat"][first], pre["xlon"][first]
F = era5.ERA5(c.p("ERA5 forcing directory"), c.p("ERA5 forcing tile to grid mapping file"), lat, lon,
              interp=c.s("Spatial interpolation method (met forcing)"))
dtm = float(pre["dtbl"][0])
print(f"{n} calls, {ntile} tiles, {n // ntile} steps, model step {dtm:.0f} s; first record {t[0].tolist()}")
res = {k: [0, 0, 0.0, 0.0] for k in ("Tair", "SWdown", "LWdown", "Wind_E", "Wind_N", "PSurf", "Qair", "QV=q/(1-q)", "Rainf")}
sw_bad = []
shift = float(os.environ.get("ERA5_SHIFT_S", "0"))                           # seconds added to the dump time to get LIS time
for s in range(min(n // ntile, maxsteps)):
    sl = slice(s * ntile, (s + 1) * ntile)
    tt = t[sl][0]
    now = dt.datetime(*[int(x) for x in tt]) + dt.timedelta(seconds=shift)
    o = F.at(now)
    qv = pre["QV_CURR"][sl, 0]
    comp = {"Tair": (o["Tair"], pre["T_PHY"][sl, 0]), "SWdown": (o["SWdown"], pre["SWDOWN"][sl]), "LWdown": (o["LWdown"], pre["GLW"][sl]),
            "Wind_E": (o["Wind_E"], pre["U_PHY"][sl, 0]), "Wind_N": (o["Wind_N"], pre["V_PHY"][sl, 0]), "PSurf": (o["PSurf"], pre["P8W"][sl, 0]),
            "Qair": (o["Qair"], qv / (f32(1) + qv)), "QV=q/(1-q)": (o["Qair"] / (f32(1) - o["Qair"]), qv), "Rainf": (o["Rainf"], pre["RAINBL"][sl] / pre["dtbl"][sl])}
    for k, (a, b) in comp.items():
        r = res[k]; a = np.asarray(a, f32); b = np.asarray(b, f32)
        r[0] += a.size; r[1] += int((a == b).sum())
        r[2] = max(r[2], float(np.abs(a.astype(float) - b).max()))
        r[3] = max(r[3], float((np.abs(a.astype(float) - b) / np.maximum(np.abs(b), 1e-30)).max()))
        if k == "SWdown":
            bad = a != b
            if bad.any():
                sw_bad.extend(b[bad].tolist())
print(f"{'variable':8s} {'values':>9s} {'bitwise':>9s} {'%':>7s} {'max abs':>10s} {'max rel':>10s}")
for k, (nv, nb, ma, mr) in res.items():
    print(f"{k:8s} {nv:9d} {nb:9d} {100 * nb / nv:7.2f} {ma:10.3e} {mr:10.3e}")
if sw_bad:
    sb = np.array(sw_bad)
    print(f"SWdown mismatches: {sb.size}; their SWdown (W m-2): min {sb.min():.3g}, median {np.median(sb):.3g}, max {sb.max():.3g}; "
          f"{100 * (sb < 100).mean():.0f}% are below 100 W m-2")
