"""End-to-end LIS-style Noah-MP 5.0 retrospective run in Python/JAX: config + LDT parameter file + NLDAS-2 forcing ->
time-averaged / accumulated / instantaneous history files with the variables of the LIS Noah-MP output table."""
import sys, os, time, datetime as dt
import numpy as np
import jax, jax.numpy as jnp
import jax.experimental
import netCDF4 as nc
from lisf_noahmp_jax.driver.params_mp50 import SetupMP50
from lisf_noahmp_jax.driver.forcing import NLDAS2, MERRA2
from lisf_noahmp_jax.driver.era5 import ERA5
from lisf_noahmp_jax.driver import model_mp, pert as pertmod

f32 = np.float32
from lisf_noahmp_jax.driver import output_table as otab
UDEF = f32(-9999.0)


ROUTING_VARS = [  # (file name, source key, units, standard_name, long_name, tavg)
    ("Streamflow_tavg", "rivout", "m3 s-1", "streamflow", "streamflow"),
    ("RiverStor_inst", "rivsto", "m3", "River_Water_Storage", "River Water Storage"),
    ("RiverDepth_inst", "rivdph", "m", "River_Depth", "River Depth"),
    ("RiverFlowVelocity_inst", "rivvel", "m s-1", "River_Flow_Velocity", "River Flow Velocity"),
    ("FloodQ_inst", "fldout", "m3 s-1", "Floodplain_Water_Discharge", "Floodplain Water Discharge"),
    ("FloodStor_inst", "fldsto", "m3", "Floodplain_Water_Storage", "Floodplain Water Storage"),
    ("FloodDepth_inst", "flddph", "m", "Floodplain_Depth", "Floodplain Depth"),
    ("FloodVelocity_inst", "fldvel", "m s-1", "Floodplain Flow Velocity", "Floodplain_Flow_Velocity"),
    ("FloodedFrac_inst", "fldfrc", "-", "Flooded Fraction", "Flooded_Fraction"),
    ("FloodedArea_inst", "fldare", "m2", "Flooded Area", "Flooded_Area"),
    ("SurfElev_inst", "sfcelv", "m", "Surface Water Elevation", "Surface_Water_Elevation"),
    ("RunoffStor_inst", "roffsto", "mm", "Runoff Reservoir Storage", "Runoff_Reservoir_Storage"),
    ("BaseflowStor_inst", "basfsto", "mm", "Baseflow Reservoir Storage", "Baseflow_Reservoir_Storage"),
    ("SWS_inst", "surfws", "mm", "Surface Water Storage", "Surface_Water_Storage"),
]


def write_routing_hist(path, S, HP, label, vals):
    """LIS_HIST file of the HyMAP2 router (ROUTING/): vals maps source key -> (nseq,) array."""
    ds = nc.Dataset(path, "w", format="NETCDF4")
    ds.createDimension("east_west", S.nc); ds.createDimension("north_south", S.nr); ds.createDimension("time", 1)
    ds.missing_value = f32(-9999.0); ds.title = "LIS routing output (Python/JAX port)"
    ds.MAP_PROJECTION = "EQUIDISTANT CYLINDRICAL"; ds.DX = f32(0.125); ds.DY = f32(0.125)
    ds.SOUTH_WEST_CORNER_LAT = f32(S.glat1d.min()); ds.SOUTH_WEST_CORNER_LON = f32(S.glon1d.min())
    la = ds.createVariable("lat", "f4", ("north_south",)); lo = ds.createVariable("lon", "f4", ("east_west",))
    tv = ds.createVariable("time", "f4", ("time",)); tv.units = f"minutes since {label:%Y-%m-%d %H:%M:%S}"; tv[:] = 0.0
    la[:] = S.glat1d; lo[:] = S.glon1d
    for name, key, u, sn, ln in ROUTING_VARS:
        x = ds.createVariable(name, "f4", ("north_south", "east_west"), fill_value=f32(-9999.0))
        x.units, x.standard_name, x.long_name = u, sn, ln
        g = np.full((S.nr, S.nc), -9999.0, f32); g[HP.rows, HP.cols] = vals[key]
        x[:] = g
    ds.close()


def write_hist(path, S, label, fields):
    """One LIS_HIST file. fields: list of (variable name, data, layered, (units, standard_name, long_name), base name) from output_table.assemble."""
    nr, ncol = S.nr, S.nc
    ds = nc.Dataset(path, "w", format="NETCDF4")
    ds.createDimension("east_west", ncol); ds.createDimension("north_south", nr); ds.createDimension("time", 1)
    ds.missing_value = f32(-9999.0); ds.NUM_SOIL_LAYERS = np.int32(4)
    ds.SOIL_LAYER_THICKNESSES = (S.sldpth * 100).astype(f32)
    ds.title = "LIS land surface model output (Python/JAX port)"
    dy_ = abs(float(S.glat1d[1] - S.glat1d[0])) if len(S.glat1d) > 1 else 0.25       # grid spacing from the domain, not a constant
    dx_ = abs(float(S.glon1d[1] - S.glon1d[0])) if len(S.glon1d) > 1 else 0.25
    ds.MAP_PROJECTION = "EQUIDISTANT CYLINDRICAL"; ds.DX = f32(round(dx_, 6)); ds.DY = f32(round(dy_, 6))
    ds.SOUTH_WEST_CORNER_LAT = f32(S.glat1d.min()); ds.SOUTH_WEST_CORNER_LON = f32(S.glon1d.min())
    la = ds.createVariable("lat", "f4", ("north_south",)); lo = ds.createVariable("lon", "f4", ("east_west",))
    tv = ds.createVariable("time", "f4", ("time",)); tv.units = f"minutes since {label:%Y-%m-%d %H:%M:%S}"; tv[:] = 0.0
    la[:] = S.glat1d; lo[:] = S.glon1d

    flat = np.asarray(S.rows, np.int64) * ncol + np.asarray(S.cols, np.int64)         # one index instead of two: the same grid, built faster

    def grid(a):
        g = np.full(nr * ncol, -9999.0, f32); g[flat] = a; return g.reshape(nr, ncol)

    for name, arr, layered, (u, sn, ln), base in fields:
        if layered:
            dn = f"{base}_profiles"
            if dn not in ds.dimensions:
                ds.createDimension(dn, len(arr))
            dims = (dn, "north_south", "east_west")
        else:
            dims = ("north_south", "east_west")
        x = ds.createVariable(name, "f4", dims, fill_value=f32(-9999.0))
        x.units, x.standard_name, x.long_name = u, sn, ln
        x[:] = np.stack([grid(a) for a in arr]) if layered else grid(arr)
    ds.close()


def month_d_new_index(now):
    """noahmp_driver_50 month_d_new: months (0-based) and weight for the 12 monthly values taken as valid on the 15th (leap February)."""
    import calendar
    nd = lambda m, y=now.year: 29 if (m == 2 and calendar.isleap(y)) else [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    m, d = now.month, now.day
    if d == 15:
        return m - 1, m - 1, 0.0
    if d < 15:
        pm = 12 if m == 1 else m - 1
        return pm - 1, m - 1, float(np.float32(nd(pm) - 15 + d) / np.float32(nd(pm)))
    qm = 1 if m == 12 else m + 1
    return m - 1, qm - 1, float(np.float32(d - 15) / np.float32(nd(m)))


class LaiTracker:
    """Input LAI of Noah-MP dveg 7, 8, 9 as LIS supplies it (LIS_read_lai, 'LAI data source: LDT', monthly climatology): the two monthly maps are
    re-read when the mid-month alarm rings (first step of the 16th, and at the start), so they always are the pair of the interpolation weights
    (mid-month rule of LIS_computeTemporalWeights); LAI = wt1*map1 + wt2*map2 in double precision, then cast to single."""
    JULM = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)

    def __init__(self, lai_mon, dt_s):
        self.L = np.asarray(lai_mon, np.float64)           # (12, n)

    @classmethod
    def weights(cls, now):
        """(mo1, mo2, wt1, wt2) with 1-based months, as LIS_computeTemporalWeights('monthly')"""
        mo, da = now.month, now.day
        mo2 = mo + (1 if da > 15 else 0)
        if mo2 == 1:
            mo2 = 13
        mo1 = mo2 - 1
        juld = cls.JULM[mo - 1] + da
        if mo == 3 and now.year % 4 == 0:
            juld += 1
        if juld <= 15:
            juld += 365
        day2 = float(cls.JULM[mo2 - 1] + 15)
        if mo2 == 3 and now.year % 4 == 0:
            day2 += 1
        day1 = float(cls.JULM[mo1 - 1] + 15)
        wt1 = np.float32((np.float32(day2) - np.float32(juld)) / np.float32(day2 - day1))
        wt2 = np.float32((np.float32(juld) - np.float32(day1)) / np.float32(day2 - day1))
        return (1 if mo1 == 13 else mo1), (1 if mo2 == 13 else mo2), wt1, wt2

    def tlai(self, now):
        """LAI of the model step that starts at `now`"""
        mo1, mo2, wt1, wt2 = self.weights(now)
        t = np.float64(wt1) * self.L[mo1 - 1] + np.float64(wt2) * self.L[mo2 - 1]
        return t.astype(f32)


def make_chunk(S, step):
    def chunk(par, stat, st, rawK, tmK):
        def body(carry, x):
            st, sm, cnt, last, mn, mx, rh = carry
            raw, tm = x
            st, diag = step(par, stat, st, raw, tm)
            # LIS_histDataMod.diagnoseDataEntry: only defined values (not -9999) enter a window
            ok = {k: diag[k] != f32(-9999.0) for k in diag}
            sm = {k: sm[k] + jnp.where(ok[k], diag[k], f32(0.0)) for k in sm}
            cnt = {k: cnt[k] + ok[k].astype(f32) for k in cnt}
            last = {k: jnp.where(ok[k], diag[k], last[k]) for k in last}
            mn = {k: jnp.where(ok[k], jnp.minimum(mn[k], diag[k]), mn[k]) for k in mn}
            mx = {k: jnp.where(ok[k], jnp.maximum(mx[k], diag[k]), mx[k]) for k in mx}
            # RHMin bookkeeping (NoahMP50_main): updated when tair is below the running minimum of the interval
            tair, qair, ps = raw["tair"], raw["qair"], raw["psurf"]
            lower = tair < rh["tmin"]
            es = 611.0 * jnp.exp(2.501E6 / 461.0 * (1. / 273.15 - 1. / tair))
            q2sat = 0.622 * es / (ps - (1. - 0.622) * es)
            rh = {"tmin": jnp.where(lower, tair, rh["tmin"]), "rhmin": jnp.where(lower, qair / q2sat, rh["rhmin"])}
            return (st, sm, cnt, last, mn, mx, rh), (diag["RunsfRate"], diag["RunsbRate"])
        d0 = jax.eval_shape(lambda: step(par, stat, st, jax.tree_util.tree_map(lambda a: a[0], rawK),
                                         jax.tree_util.tree_map(lambda a: a[0], tmK))[1])
        fill = lambda v: {k: jnp.full(a.shape, v, a.dtype) for k, a in d0.items()}
        rh0 = {"tmin": jnp.full_like(rawK["tair"][0], 999.0), "rhmin": st["RHMIN"]}
        init = (st, fill(0.0), fill(0.0), fill(-9999.0), fill(3.0e38), fill(-3.0e38), rh0)
        (st2, sm, cnt, last, mn, mx, rh), ys = jax.lax.scan(body, init, (rawK, tmK))
        st2 = dict(st2); st2["RHMIN"] = rh["rhmin"]
        return st2, (sm, cnt, last, mn, mx), ys
    return jax.jit(chunk)


UNDEF = f32(-9999.0)

# Runoff units handed to the HYMAP2 router. The router takes kg m-2 s-1. The Fortran hand-off of Noah-MP 5.0 in LIS 7.8 (lis/surfacemodels/land/noahmp.5.0/routing/
# noahmp50_getrunoffs_hymap2.F90, marked "!units?" in the source) passes NoahMP50_struc%runsf and %runsb, which Noah-MP 5.0 stores as an amount per model time step (kg m-2;
# the history writer divides them by the step to get kg m-2 s-1), so the router receives a value the length of the time step (900 s in the CONUS test) too large. The runoff
# reservoirs of the stock Fortran run are exactly that factor above those of a run that hands over the rate. "rate" (default): the physically consistent hand-off.
# "lis-amount": reproduces LIS 7.8; set LISJAX_HYMAP2_RUNOFF=lis-amount to compare with a stock Fortran run (docs/reports/HYMAP2_NOAHMP50_20261215.md).
HY_UNITS = os.environ.get("LISJAX_HYMAP2_RUNOFF", "rate")
assert HY_UNITS in ("rate", "lis-amount"), "LISJAX_HYMAP2_RUNOFF must be rate or lis-amount"
# (restart name, units, source) ; 2-D variables are (nlayer, ntiles)
RST_SCALARS = [("SFCRUNOFF", "m", "SFCRUNOFF"), ("UDRRUNOFF", "m", "UDRRUNOFF"), ("SNEQV", "mm", "SWE"), ("SNOWH", "m", "SNDPTH"),
               ("ACSNOM", "-", "ACSNOM"), ("ACSNOW", "mm", "ACSNOW"), ("ISNOW", "-", "ISNOW"), ("TV", "K", "TV"), ("TG", "K", "TG"),
               ("CANICE", "mm", "CANICE"), ("CANLIQ", "mm", "CANLIQ"), ("EAH", "Pa", "EAH"), ("TAH", "K", "TAH"), ("CM", "-", "CM"),
               ("CH", "-", "CH"), ("FWET", "-", "FWET"), ("SNEQVO", "mm h2o", "SNEQVO"), ("ALBOLD", "-", "ALBOLD"),
               ("QSNOW", "mm/s", "QSNOW"), ("WSLAKE", "mm", "WSLAKE"), ("ZWT", "m", "ZWT"), ("WA", "mm", "WA"), ("WT", "mm", "WT"),
               ("LFMASS", "g/m2", "LFMASS"), ("RTMASS", "g/m2", "RTMASS"), ("STMASS", "g/m2", "STMASS"), ("WOOD", "g/m2", "WOOD"),
               ("STBLCP", "g/m2", "STBLCP"), ("FASTCP", "g/m2", "FASTCP"), ("LAI", "-", "PLAI"), ("SAI", "-", "PSAI"),
               ("TAUSS", "-", "TAUSS"), ("SMCWTD", "-", "SMCWTD"), ("DEEPRECH", "-", "DEEPRECH"), ("RECH", "-", "RECH"),
               ("GRAIN", "g/m2", "GRAIN"), ("GDD", "-", "GDD")]
GLACIER_UNDEF = "TV CANICE CANLIQ EAH TAH FWET WA WT LFMASS RTMASS STMASS WOOD STBLCP FASTCP LAI SAI GRAIN GDD".split()


def write_restart(path, S, st, now):
    """LIS_RST_NoahMP50-style restart (same variable names/layout as the Fortran writer)."""
    st = {k: np.asarray(v) for k, v in st.items()}
    ntl = len(st["SWE"])
    ds = nc.Dataset(path, "w", format="NETCDF4")
    ds.createDimension("ntiles", len(st["SWE"])); ds.createDimension("dim1", 7); ds.createDimension("dim2", 4)   # ensemble members are contiguous tiles
    ds.createDimension("dim3", 3); ds.createDimension("dim4", 1); ds.createDimension("time", 1)
    ds.missing_value = f32(-9999.0); ds.title = "LIS land surface model restart (Python/JAX port)"; ds.source = "NoahMP50"
    g = S.glacier_idx
    DROP50 = ("SMCWTD", "DEEPRECH", "RECH")

    def put(name, a, dims, units):
        x = ds.createVariable(name, "f4", dims); x.units = units; x[:] = np.asarray(a, f32)
    canwat = (st["CANLIQ"] + st["CANICE"]).astype(f32)
    canwat[g] = UNDEF
    for name, units, key in RST_SCALARS[:2]:
        put(name, st[key], ("ntiles",), units)
    put("SMC", st["SMC"].T, ("dim2", "ntiles"), "m3/m3"); put("SH2O", st["SMH2O"].T, ("dim2", "ntiles"), "m3/m3")
    put("TSLB", st["STC"][:, 3:].T, ("dim2", "ntiles"), "K")
    put("SNEQV", st["SWE"], ("ntiles",), "mm"); put("SNOWH", st["SNDPTH"], ("ntiles",), "m"); put("CANWAT", canwat, ("ntiles",), "mm")
    for name, units, key in RST_SCALARS[4:]:
        if name in DROP50:
            continue
        a = np.asarray(st[key], f32).copy()
        if name in GLACIER_UNDEF:
            a[g] = UNDEF
        put(name, a, ("ntiles",), units)
        if name == "WT":
            put("TSNO", st["STC"][:, :3].T, ("dim3", "ntiles"), "K"); put("ZSS", st["ZSNSO"].T, ("dim1", "ntiles"), "m")
            put("SNOWICE", st["SNICE"].T, ("dim3", "ntiles"), "mm"); put("SNOWLIQ", st["SNLIQ"].T, ("dim3", "ntiles"), "mm")
    put("PGS", np.asarray(st["PGS"], f32) if "PGS" in st else np.zeros(ntl, f32), ("ntiles",), "-")
    # the restart also carries the soil-timestep accumulators (reset at every step when the soil step equals the model step)
    for nm_ in ("ACC_SSOIL", "ACC_QINSUR", "ACC_QSEVA", "ACC_DWATER", "ACC_PRCP", "ACC_ECAN", "ACC_ETRAN", "ACC_EDIR"):
        put(nm_, np.zeros(ntl, f32), ("ntiles",), "-")
    put("ACC_ETRANI", np.zeros((4, ntl), f32), ("dim2", "ntiles"), "-")
    la = ds.createVariable("lat", "f4", ("ntiles",)); lo = ds.createVariable("lon", "f4", ("ntiles",))
    la[:] = np.repeat(S.lat, ntl // S.ntile); lo[:] = np.repeat(S.lon, ntl // S.ntile)
    tv = ds.createVariable("time", "f4", ("time",)); tv.units = f"minutes since {now:%Y-%m-%d %H:%M:%S}"; tv[:] = 0.0
    ds.close()


def read_restart(path, S, st):
    """Warm start from a LIS_RST_NoahMP50 file; returns updated state dict (numpy)."""
    d = nc.Dataset(path)
    A = lambda k: np.array(d[k][:], f32)
    st = {k: np.array(v) for k, v in st.items()}
    for name, units, key in RST_SCALARS:
        if name not in d.variables:             # restarts have no SMCWTD / DEEPRECH / RECH / SMOISEQ
            continue
        st[key] = A(name).astype(np.int32) if key == "ISNOW" else A(name)
    if "PGS" in st and "PGS" in d.variables:                # dynamic crop model: growth stage
        st["PGS"] = A("PGS")
    st["SMC"] = A("SMC").T; st["SMH2O"] = A("SH2O").T
    st["STC"] = np.concatenate([A("TSNO").T, A("TSLB").T], 1)
    st["ZSNSO"] = A("ZSS").T; st["SNICE"] = A("SNOWICE").T; st["SNLIQ"] = A("SNOWLIQ").T
    if "SMOISEQ" in d.variables:
        st["SMOISEQ"] = A("SMOISEQ").T
    return st


FORC_FIELDS = {"Incident Shortwave Radiation Level 001": "swd", "Incident Longwave Radiation Level 001": "lwd",
               "Rainfall Rate Level 001": "pcp"}


def read_forc_attribs(path):
    """forcing_attribs.txt: min/max of each perturbed forcing field (names as in the file)."""
    L = [l.rstrip("\n") for l in open(path) if not l.startswith("#")]
    n = int(L[0]); out = {}
    for i in range(n):
        out[L[1 + 2 * i].strip()] = tuple(float(x) for x in L[2 + 2 * i].split())
    return out


def parse_interval(s):
    s = s.strip().lower()
    for suf, mul in (("hr", 3600), ("mn", 60), ("da", 86400), ("ss", 1)):
        if s.endswith(suf):
            return int(s[: -len(suf)]) * mul
    return int(s)


def ens_mean(v, nens):
    """grid-space output of an ensemble run: mean over the members of each cell, ignoring undefined (-9999) members."""
    a = np.asarray(v, f32).reshape(-1, nens)
    ok = a > -9000.0
    s = np.zeros(a.shape[0], f32)
    for m in range(nens):
        s = s + np.where(ok[:, m], a[:, m], f32(0))
    cnt = ok.sum(1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1).astype(f32), UDEF).astype(f32)


def day0_and_len(now):
    y = now.year
    yl = 365
    if y % 4 == 0:
        yl = 366
        if y % 100 == 0:
            yl = 365
            if y % 400 == 0:
                yl = 366
    return (now.date() - dt.date(y, 1, 1)).days, yl


def run(cfg_path, base_dir, forcing_dir, out_dir, start, end, out_interval_h=6, progress=True, timing=None,
        restart_in=None, restart_out=None):
    tm_ = {"setup": 0.0, "forcing_host": 0.0, "device": 0.0, "output": 0.0, "chunk_device_s": []}
    t_all = time.time(); t = time.time()
    from lisf_noahmp_jax.driver.config import Config as _Cfg
    lsm = _Cfg(cfg_path).s("Land surface model")
    if lsm != "Noah-MP.5.0":
        raise ValueError(f"land surface model {lsm!r} is not supported (only Noah-MP.5.0)")
    S = SetupMP50(cfg_path, base_dir)
    src = S.cfg.s("Met forcing sources")
    P_ = lambda p: p if p.startswith("/") else f"{base_dir}/{p}"
    if src.startswith("NLDAS2"):
        from lisf_noahmp_jax.driver.forcing import forcing_source
        ffmt, fd = forcing_source(S.cfg.s, src)
        F = NLDAS2(P_(fd), S.lat, S.lon, fmt=ffmt, t_ref=start)
    elif src == "MERRA2":
        F = MERRA2(P_(S.cfg.s("MERRA2 forcing directory")), S.lat, S.lon)
    elif src == "ERA5":
        F = ERA5(P_(S.cfg.p("ERA5 forcing directory")), P_(S.cfg.p("ERA5 forcing tile to grid mapping file")), S.lat, S.lon,
                 interp=S.cfg.s("Spatial interpolation method (met forcing)"))
    else:
        raise ValueError(f"forcing source {src!r} not ported")
    nens = S.cfg.i("Number of ensembles per tile") if "Number of ensembles per tile" in S.cfg.d else 1
    ncell = S.ntile
    rep = (lambda a: np.repeat(a, nens, axis=0)) if nens > 1 else (lambda a: a)
    if nens > 1:
        S.glacier_idx = (S.glacier_idx[:, None] * nens + np.arange(nens)[None, :]).ravel().astype(np.int32)
    from ..physics import noahmp50_jax, noahmp50_glacier_jax
    step = model_mp.make_step(S, jit=False, phys=noahmp50_jax, glac=noahmp50_glacier_jax)
    chunk = make_chunk(S, step)
    if os.environ.get("LISJAX_EXEC_CACHE"):
        from lisf_noahmp_jax.driver.exec_cache import ChunkExecutable
        chunk = ChunkExecutable(chunk, os.environ["LISJAX_EXEC_CACHE"], extra=repr((sorted(S.o.items()), S.dt, S.dz8w, S.dx, S.veg["ISURBAN"], nens,
                                                                         # every constant the compiled step captured from the setup (the rest enters as arguments)
                                                                         np.asarray(S.zsoil).tobytes(), np.asarray(getattr(S, "glacier_idx", [])).tobytes())))
    FP = None
    if S.cfg.s("Forcing perturbation algorithm").lower() != "none":
        assert S.cfg.s("Forcing perturbation algorithm") == "GMAO scheme"
        names, spec = pertmod.read_pert_attrs(P_(S.cfg.s("Forcing perturbation attributes file")), 3)
        fattr = read_forc_attribs(P_(S.cfg.s("Forcing attributes file")))
        FP = dict(P=pertmod.ForcingPerturb(S.nc, S.nr, nens, spec, S.dt, names=names), names=names, spec=spec, attr=fattr,
                  interval=parse_interval(S.cfg.s("Forcing perturbation frequency")))
    DA = None
    if "Data assimilation algorithm" in S.cfg.d and S.cfg.s("Data assimilation algorithm").lower() != "none":
        from lisf_noahmp_jax.driver.da import SoilMoistureDA
        DA = SoilMoistureDA(S, S.cfg, P_, nens, S.dt, parse_interval)
    HY = None
    if "Routing model" in S.cfg.d and S.cfg.s("Routing model").lower() != "none":
        from lisf_noahmp_jax.driver import hymap2
        assert nens == 1, "routing is ported for single-member runs"
        hc = hymap2.hymap2_config(S.cfg, parse_interval)
        HP = hymap2.HyMAP2Params(P_(S.cfg.s("LIS domain and parameter data file")), hc)
        tile_of = np.full((S.nr, S.nc), -1, np.int64); tile_of[S.rows, S.cols] = np.arange(S.ntile)
        HY = dict(P=HP, step=hymap2.make_router(HP), st=hymap2.initial_state(HP), cfg=hc,
                  tile=jnp.asarray(tile_of[HP.rows, HP.cols]), acc=None, n=0)
    if "Model output attributes file" not in S.cfg.d:
        raise ValueError("'Model output attributes file' is not set in the configuration (LIS needs it; the port writes the variables it selects)")
    tbl_path = P_(S.cfg.p("Model output attributes file"))
    if not os.path.exists(tbl_path):
        raise FileNotFoundError(f"model output attributes file not found: {tbl_path}")
    out_table = otab.read_table(tbl_path)
    _w, _na, _std = otab.selected(out_table)
    if _na:
        print(f"[output table] selected but not available in the port, not written: {' '.join(_na)}", flush=True)
    if _std:
        print(f"[output table] standard deviation (std? = 1) is not supported, ignored for: {' '.join(_std)}", flush=True)
    lai_trk = LaiTracker(S.lai_mon, S.dt) if S.o["dveg"] in (7, 8, 9) else None
    par = {k: jnp.asarray(rep(v)) for k, v in S.par.items()}
    stat = {"lat": jnp.asarray(rep(S.lat)), "lon": jnp.asarray(rep(S.lon)), "tbot": jnp.asarray(rep(S.tbot)),
            "fvgmax": jnp.asarray(rep(S.fvgmax)), "vegt": jnp.asarray(rep(S.vegt)),
            "green": jnp.asarray(rep((S.green * f32(100.0)).T))}          # monthly green fraction [%] (n, 12), for dveg 1, 6, 7
    if getattr(S, "td_fraction", None) is not None:
        stat["td_fraction"] = jnp.asarray(rep(S.td_fraction))
    st0 = S.initial_state()
    st0["RHMIN"] = np.full(ncell, 999.0, f32)
    if restart_in:
        st0 = read_restart(restart_in, S, st0)
    else:
        # coldstart first-step fix-ups (noahmp_driver_50: itimestep == 1)
        first = F.at(start + dt.timedelta(seconds=S.dt))
        q2 = first["Qair"] / (f32(1) - first["Qair"])
        st0["EAH"] = (first["PSurf"] * (q2 / (f32(0.622) + q2))).astype(f32)
        st0["TAH"] = first["Tair"].astype(f32)
        st0["CM"] = np.full(ncell, 0.1, f32); st0["CH"] = np.full(ncell, 0.1, f32)
    st0 = {k: rep(v) for k, v in st0.items()}
    st = {k: jnp.asarray(v) for k, v in st0.items()}
    static_out = {"Landmask": np.ones(S.ntile, f32), "Landcover": S.vegt.astype(f32), "Soiltype": S.soiltyp.astype(f32),
                  "Elevation": S.static["ELEVATION"]}
    from types import SimpleNamespace
    from lisf_noahmp_jax.driver.asyncout import AsyncWriter
    W = AsyncWriter()
    grid_ = SimpleNamespace(nr=S.nr, nc=S.nc, rows=S.rows, cols=S.cols, glat1d=S.glat1d, glon1d=S.glon1d, sldpth=S.sldpth)    # what write_hist needs
    tm_["setup"] += time.time() - t
    nstep = int((end - start).total_seconds() // S.dt)
    K = out_interval_h * 3600 // S.dt
    def build_forcing(c0):
        t_b = time.time()
        times = [start + dt.timedelta(seconds=S.dt * (s + 1)) for s in range(c0, min(c0 + K, nstep))]
        raws, tms = [], []
        for now in times:
            o = F.at(now)
            raw = {"tair": o["Tair"], "qair": o["Qair"], "swd": o["SWdown"], "lwd": o["LWdown"],
                   "psurf": o["PSurf"], "pcp": o["Rainf"], "u": o["Wind_E"], "v": o["Wind_N"]}
            raw = {k: rep(v) for k, v in raw.items()}
            if lai_trk is not None:
                raw["lai_in"] = rep(lai_trk.tlai(now - dt.timedelta(seconds=S.dt)))
            if FP is not None and (now.hour * 3600 + now.minute * 60 + now.second) % FP["interval"] == 0:
                pr = FP["P"].get_pert()
                for item, fi in enumerate(FP["P"].order):
                    nm_ = FP["names"][fi]
                    key = FORC_FIELDS[nm_]
                    p = pr[item][S.cols, S.rows, :]                                  # (ncell, nens)
                    base = {"swd": o["SWdown"], "lwd": o["LWdown"], "pcp": o["Rainf"]}[key]
                    mn, mx = FP["attr"][nm_]
                    raw[key] = pertmod.apply_forcing_perturbation(base, p, FP["spec"][fi]["typ"], mn, mx).reshape(-1)
            raws.append(raw)
            d0, yl = day0_and_len(now)
            pm, qm, fac = month_d_new_index(now)
            tms.append({"julian0": f32(d0), "gmt": f32(now.hour) + f32(now.minute) / f32(60.) + f32(now.second) / f32(3600.),
                        "yearlen": f32(yl), "hour": f32(now.hour), "gprev": f32(pm), "gpost": f32(qm), "gfac": f32(fac)})
        rawK = {k: np.stack([r[k] for r in raws]).astype(f32) for k in raws[0]}
        tmK = {k: np.array([r[k] for r in tms], f32) for k in tms[0]}
        tm_["forcing_build"] = tm_.get("forcing_build", 0.0) + time.time() - t_b          # summed over threads
        return times, {k: jnp.asarray(v) for k, v in rawK.items()}, {k: jnp.asarray(v) for k, v in tmK.items()}      # host -> device here, off the main thread

    import threading
    from concurrent.futures import ThreadPoolExecutor
    # Forcing of the next chunks is built in background threads while the device and the writers work (numpy releases the GIL in its loops).
    # The stateful perturbation scheme must run in order, so it keeps the serial path.
    NT = int(os.environ.get("LISJAX_FORCING_THREADS", "4")) if FP is None else 0
    fex = ThreadPoolExecutor(NT) if NT > 1 else None
    starts = list(range(0, nstep, K))
    futs = {}

    def get_forcing(i):
        if fex is None:
            return build_forcing(starts[i])
        for j in range(i, min(i + NT + 1, len(starts))):
            if j not in futs:
                futs[j] = fex.submit(build_forcing, starts[j])
        return futs.pop(i).result()

    WN = ("sm", "cnt", "last", "mn", "mx")
    need = otab.needed_windows(out_table)
    order = [(i, k) for i, w in enumerate(WN) for k in need[w]]
    packer = {}

    def pack(accs):
        """Selected windows of one chunk -> one float32 vector on the device (a separate small program: the chunk itself is untouched)."""
        return jnp.concatenate([jnp.ravel(accs[i][k]) for i, k in order])

    pack_j = jax.jit(pack)

    def fetch(accs):
        """Device -> host, one transfer: dict of the windows assemble() reads (the same values as copying every array)."""
        if "ok" not in packer:
            packer["ok"] = all(accs[i][k].dtype == jnp.float32 for i, k in order)
            packer["shapes"] = [accs[i][k].shape for i, k in order]
        if not packer["ok"]:
            sel = tuple({k: accs[i][k] for k in need[w]} for i, w in enumerate(WN))
            return tuple(jax.device_get(d) for d in sel)
        flat = np.asarray(pack_j(accs))
        out = tuple({} for _ in WN); o = 0
        for (i, k), shp in zip(order, packer["shapes"]):
            n = int(np.prod(shp)); out[i][k] = flat[o:o + n].reshape(shp); o += n
        return out

    def emit(win, rhmin, now):
        """Windows of one chunk (host arrays) -> fields of the table -> a history file handed to the writer processes. Runs in a small thread pool."""
        sm_, cnt_, last_, mn_, mx_ = win
        special = {"RHMin": np.asarray(rhmin) * f32(100.0)}
        if nens > 1:
            em = lambda d: {k: ens_mean(v, nens) for k, v in d.items()}
            sm_, cnt_, last_, mn_, mx_ = em(sm_), em(cnt_), em(last_), em(mn_), em(mx_)
            special = em(special)
        d = f"{out_dir}/SURFACEMODEL/{now:%Y%m}"; os.makedirs(d, exist_ok=True)
        t_c = time.time()
        fields = otab.assemble(out_table, sm_, cnt_, last_, mn_, mx_, static_out, special)
        t_d = time.time()
        W.submit_fields(write_hist, f"{d}/LIS_HIST_{now:%Y%m%d%H%M}.d01.nc", grid_, now, fields)
        for k_, v_ in (("out_assemble", t_d - t_c), ("out_submit", time.time() - t_d)):
            tm_[k_] = tm_.get(k_, 0.0) + v_                     # seconds, summed over the threads

    def finish_out(accs, rhmin, now):
        """Device -> host copy of one chunk's windows (one transfer); the table fields and the file are made by the assembly threads."""
        t_a = time.time()
        win = fetch(accs)
        tm_["out_fetch"] = tm_.get("out_fetch", 0.0) + time.time() - t_a
        afut.append(aex.submit(emit, win, rhmin, now))
        while len(afut) > 8:
            afut.pop(0).result()

    sm_ = cnt_ = last_ = mn_ = mx_ = None
    sync = HY is not None or DA is not None          # routing and assimilation need this chunk's results before the next one
    pending = None
    oex = ThreadPoolExecutor(1)
    aex = ThreadPoolExecutor(int(os.environ.get("LISJAX_ASSEMBLE_THREADS", "3")))
    ofut = []
    afut = []
    for ci, c0 in enumerate(starts):
        t = time.time()
        times, rawK, tmK = get_forcing(ci)
        tm_["forcing_host"] += time.time() - t
        t = time.time()
        st, accs, ys = chunk(par, stat, st, rawK, tmK)
        now = times[-1]
        if sync:
            jax.block_until_ready(accs)
            tm_["device"] += time.time() - t; tm_["chunk_device_s"].append(time.time() - t)
            t = time.time()
            finish_out(accs, st["RHMIN"], now)
        else:
            tm_["chunk_device_s"].append(time.time() - t)        # dispatch only: the chunk runs while the previous one is written
            tm_["device"] += time.time() - t
            t = time.time()
            ofut.append(oex.submit(finish_out, accs, st["RHMIN"], now))      # copy, assemble and hand to the writers in order, off the main thread
            while len(ofut) > 6:                                            # at most 6 chunks of windows alive on the device
                ofut.pop(0).result()
        if HY is not None:
            t_r = time.time()
            rsf, rsb = np.asarray(ys[0]), np.asarray(ys[1])                     # (K, ntile) mm/s
            if HY_UNITS == "lis-amount":                                        # what LIS 7.8 hands to HYMAP2 for Noah-MP 5.0 (see HY_UNITS)
                rsf, rsb = rsf * f32(S.dt), rsb * f32(S.dt)
            dtr = int(HY["cfg"]["dt"])
            for si, now_s in enumerate(times):
                if int((now_s - start).total_seconds()) % dtr != 0:
                    continue
                ti = HY["tile"]
                vec = lambda a: jnp.where(ti >= 0, jnp.asarray(a)[jnp.clip(ti, 0)], jnp.float32(-9999.0))
                with jax.experimental.enable_x64():
                    HY["st"], o = HY["step"](HY["st"], vec(rsf[si]), vec(rsb[si]))
                HY["last"] = o
                if os.environ.get("HYDEBUG"):
                    for kk, vv in o.items():
                        nn = int(jnp.isnan(vv).sum())
                        if nn and not HY.get("dbg_" + kk):
                            HY["dbg_" + kk] = True
                            idx = np.nonzero(np.asarray(jnp.isnan(vv)))[0][:5]
                            print(f"[HYDEBUG] {now_s}: first NaN in {kk}: {nn} cells, seq idx {idx}, row/col "
                                  f"{[(int(HY['P'].rows[i]), int(HY['P'].cols[i])) for i in idx]}", flush=True)
                HY["acc"] = o["rivout"] if HY["acc"] is None else HY["acc"] + o["rivout"]
                HY["n"] += 1
            if HY["n"] > 0 and int((now - start).total_seconds()) % int(HY["cfg"]["out_interval"]) == 0:
                vals = {k: np.asarray(v) for k, v in HY["last"].items()}
                vals["rivout"] = np.asarray(HY["acc"]) / f32(HY["n"])
                vals["roffsto"] = np.asarray(HY["st"]["roffsto"]); vals["basfsto"] = np.asarray(HY["st"]["basfsto"])
                d = f"{out_dir}/ROUTING/{now:%Y%m}"; os.makedirs(d, exist_ok=True)
                write_routing_hist(f"{d}/LIS_HIST_{now:%Y%m%d%H%M}.d01.nc", S, HY["P"], now, vals)
                HY["acc"], HY["n"] = None, 0
            tm_["routing"] = tm_.get("routing", 0.0) + time.time() - t_r
        if DA is not None:
            stn = {k: np.asarray(v) for k, v in st.items()}
            stn = DA.perturb_states(now, stn)
            stn = DA.analysis(now, stn, last_np, stn["TG"], stn["SWE"])
            st = {k: jnp.asarray(v) for k, v in stn.items()}
        tm_["output"] += time.time() - t
        if progress:
            print(f"[{now}] wrote history  ({time.time()-t_all:.1f}s elapsed)", flush=True)
    t = time.time()
    for fu in ofut:
        fu.result()
    oex.shutdown()
    for fu in afut:
        fu.result()
    aex.shutdown()
    if fex is not None:
        fex.shutdown()
    W.close()
    tm_["output"] += time.time() - t
    if restart_out:
        write_restart(restart_out, S, st, end)
    tm_["out_slotwait"] = getattr(W, "t_slotwait", 0.0)
    tm_["forcing_read"] = getattr(F, "t_read", 0.0); tm_["forcing_lockwait"] = getattr(F, "t_lockwait", 0.0)
    tm_["total"] = time.time() - t_all
    if timing is not None:
        timing.update(tm_)
    return S, st


if __name__ == "__main__":
    base = sys.argv[1]
    cfg = sys.argv[3] if len(sys.argv) > 3 else "lis.config.mp"
    start = dt.datetime.strptime(sys.argv[4], "%Y%m%d") if len(sys.argv) > 4 else dt.datetime(2017, 2, 1)
    end = dt.datetime.strptime(sys.argv[5], "%Y%m%d") if len(sys.argv) > 5 else dt.datetime(2017, 2, 2)
    tm = {}
    run(f"{base}/{cfg}", base, f"{base}/INPUT/NLDAS2.FORCING", sys.argv[2], start, end, timing=tm)
    print("TIMING", {k: (round(v, 2) if not isinstance(v, list) else [round(x, 2) for x in v]) for k, v in tm.items()})
