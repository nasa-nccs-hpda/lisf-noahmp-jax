"""NLDAS-2 hourly netCDF forcing as processed by LIS for a lat/lon domain (neighbor spatial interpolation,
linear time interpolation of state variables, zenith-angle interpolation of SWdown, previous-hour precip).
Mirrors lis/metforcing/nldas2/{get,read_nldas2a,timeinterp}_nldas2.F90 and lis/interp/zterp.F90."""
import datetime as dt
import os
import threading
import time
import numpy as np
import netCDF4 as nc
from . import timeutil as tu

f32 = np.float32
PI = f32(3.141592)


def _sin32(x):
    """sin of a single-precision value, correctly rounded to single precision (as the C library's sinf gives it; numpy's own float32 sin differs
    from it by up to a few ulp, which made about 9% of the shortwave values differ from LIS in the last bits)."""
    return np.sin(np.asarray(x, f32).astype(np.float64)).astype(f32)


def _cos32(x):
    return np.cos(np.asarray(x, f32).astype(np.float64)).astype(f32)


def _libm_trig():
    """glibc's sinf/cosf through ctypes (element by element: slow, for validation only). LISJAX_LIBM_TRIG=1 selects them; with them the ERA5 and NLDAS-2
    shortwave of the SGP case is bit-identical to LIS (the Fortran calls the same C library), without them 99.4 to 99.8% of the values are."""
    import ctypes, ctypes.util
    lib = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    lib.sinf.restype = ctypes.c_float; lib.sinf.argtypes = [ctypes.c_float]
    lib.cosf.restype = ctypes.c_float; lib.cosf.argtypes = [ctypes.c_float]

    def mk(fn):
        def g(x):
            x = np.ascontiguousarray(np.asarray(x, f32)); out = np.empty(x.shape, f32); o = out.reshape(-1)
            for i, v in enumerate(x.reshape(-1).tolist()):
                o[i] = fn(v)
            return out
        return g
    return mk(lib.sinf), mk(lib.cosf)


if os.environ.get("LISJAX_LIBM_TRIG"):
    _sin32, _cos32 = _libm_trig()

_LAT_TRIG = {}


def _lat_trig(lat):
    """sin and cos of the latitude in radians (single precision), once per set of tiles."""
    key = (lat.shape, hash(lat.tobytes()))
    if key not in _LAT_TRIG:
        if len(_LAT_TRIG) > 8:
            _LAT_TRIG.pop(next(iter(_LAT_TRIG)))
        llat = lat * PI / f32(180.0)
        _LAT_TRIG[key] = (_sin32(llat), _cos32(llat))
    return _LAT_TRIG[key]


def _coszenith(lon, lat, lhour, zone, julian):
    """Cosine of the zenith angle as LIS computes it, in single precision. The declination and the equation of time depend on the day only: they are
    evaluated once per distinct day and spread to the tiles, with the same operations as an element-wise evaluation."""
    julian = np.asarray(julian)
    uj, inv = np.unique(julian, return_inverse=True)
    gamma = f32(2) * PI * (uj - 1).astype(f32) / f32(365.0)
    dec = (f32(0.006918) - f32(0.399912) * _cos32(gamma) + f32(0.070257) * _sin32(gamma)
           - f32(0.006758) * _cos32(f32(2) * gamma) + f32(0.000907) * _sin32(f32(2) * gamma)
           - f32(0.002697) * _cos32(f32(3) * gamma) + f32(0.00148) * _sin32(f32(3) * gamma))
    et = (f32(0.000075) + f32(0.001868) * _cos32(gamma) - f32(0.032077) * _sin32(gamma)
          - f32(0.014615) * _cos32(f32(2) * gamma) - f32(0.04089) * _sin32(f32(2) * gamma)) * f32(229.18)
    sdec, cdec = _sin32(dec), _cos32(dec)
    inv = inv.reshape(julian.shape)
    dec, et, sdec, cdec = dec[inv], et[inv], sdec[inv], cdec[inv]
    ls = ((zone - 1) * 15 - 180).astype(f32)
    lcorr = f32(4.0) * (ls - lon) * f32(-1.0)
    latime = lhour + lcorr / f32(60.0) + et / f32(60.0)
    latime = np.where(latime < 0, latime + f32(24), latime)
    latime = np.where(latime > 24, latime - f32(24), latime)
    omega = (latime - f32(12.0)) * f32(-15.0) * PI / f32(180.0)
    slat, clat = _lat_trig(np.asarray(lat, f32))
    cz = sdec * slat + cdec * clat * _cos32(omega)
    return np.minimum(np.maximum(f32(0.0), cz), f32(1.0))


def _zone_of(lon):
    """LIS time zone of each tile (depends on the longitude only)."""
    zone = np.full(np.shape(lon), 25, dtype=np.int32)
    zone = np.where(zone == 25, 1, zone)      # fallthrough value (lon beyond range) -> 1
    found = np.zeros(np.shape(lon), bool)
    for i in range(1, 26):
        hit = (~found) & (lon < f32(-187.5 + 15 * i))
        zone = np.where(hit, 1 if i == 25 else i, zone)
        found |= hit
    return zone


def _localtime(gmt, lon, zone=None):
    if zone is None:
        zone = _zone_of(lon)
    change = (zone - 13).astype(f32)
    lhour = gmt + change
    lhour = np.where(lhour < 0, lhour + f32(24), lhour)
    lhour = np.where(lhour > 23, lhour - f32(24), lhour)
    return lhour.astype(f32), zone


def _cz_at(lat, lon, gmt, julian, zone, cache=None):
    """Cosine of the zenith angle of every tile at GMT hour `gmt` of day `julian` (the begin or end of an hourly interval). The value depends on
    (gmt, julian) only, so with a cache the end of one hour is reused as the begin of the next: the same function on the same inputs, the same bits."""
    key = (float(gmt), int(julian))
    if cache is not None and key in cache:
        return cache[key]
    l, z = _localtime(f32(gmt), lon, zone)
    j = np.where(l > gmt, julian - 1, julian)
    cz = _coszenith(lon, lat, l, z, j)
    if cache is not None:
        if len(cache) > 8:
            try:
                cache.pop(next(iter(cache)))
            except (KeyError, StopIteration, RuntimeError):
                pass
        cache[key] = cz
    return cz


def zterp1(lat, lon, btime, etime, mbtime, julianb, zone=None, cache=None):
    """zterp with iflag=1: returns (weight1, weight2, czbegdata, czenddata). zone, cache: optional (see _zone_of, _cz_at); results do not depend on them."""
    juliane = julianb + (1 if etime <= btime else 0)
    julianmb = julianb + (1 if mbtime < btime else 0)
    lm, zm = _localtime(f32(mbtime), lon, zone)
    jm = np.where(lm > mbtime, julianmb - 1, julianmb)
    czb = _cz_at(lat, lon, btime, julianb, zone, cache)
    cze = _cz_at(lat, lon, etime, juliane, zone, cache)
    czm = _coszenith(lon, lat, lm, zm, jm)
    w1 = np.zeros_like(czm); w2 = np.zeros_like(czm)
    dbm = mbtime - btime if btime <= mbtime else 24 - btime + mbtime
    dem = etime - mbtime if etime >= mbtime else 24 - mbtime + etime
    deb = etime - btime if etime > btime else (24 if etime == btime else 24 - btime + etime)
    ok = czm > 0.01
    bothpos = (czb > 0.01) & (cze > 0.01)
    onlye = (czb <= 0.01) & (cze > 0.01)
    onlyb = (czb > 0.01) & (cze <= 0.01)
    weighte = f32(dbm / deb); weightb = f32(dem / deb)
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = np.where(ok & bothpos, czm / czb * weightb, w1)
        w2 = np.where(ok & bothpos, czm / cze * weighte, w2)
        w1 = np.where(ok & onlyb, czm / czb, w1)
        w2 = np.where(ok & onlye, czm / cze, w2)
    return w1.astype(f32), w2.astype(f32), czb, cze



# NLDAS-2 FORA GRIB1 (NLDAS_FORA0125_H.A<date>.<HH>00.002.grb): indicatorOfParameter -> file variable (the names of the netCDF files)
GRIB_PARAM = {11: "Tair", 51: "Qair", 1: "PSurf", 33: "Wind_E", 34: "Wind_N", 205: "LWdown", 153: "CRainf_frac", 157: "CAPE", 228: "PotEvap", 61: "Rainf",
              204: "SWdown"}


def read_grib(path):
    """One hourly NLDAS-2 FORA GRIB file -> ({variable: float32 [lat, lon] array, rows south to north, -9999 where undefined}, lat 1-D, lon 1-D)."""
    import pygrib
    out = {}
    la = lo = None
    g = pygrib.open(path)
    try:
        for m in g:
            name = GRIB_PARAM.get(m.indicatorOfParameter)
            if name is None:
                continue
            lats, lons = m.latlons()
            v = np.ma.filled(np.ma.masked_values(np.ma.asarray(m.values), 9999.0), 9999.0)
            v = np.where(v == 9999.0, f32(-9999.0), v).astype(f32)
            if lats[0, 0] > lats[-1, 0]:
                v = v[::-1]; lats = lats[::-1]
            out[name] = v
            # GRIB1 keeps lat/lon in millidegrees (25.063 for 25.0625): snap to the exact cell centres, which are odd multiples of 1/16 degree on the 1/8 degree NLDAS grid
            la, lo = (np.round(lats[:, 0] * 16) / 16).astype(f32), (np.round(lons[0] * 16) / 16).astype(f32)
    finally:
        g.close()
    miss = sorted(set(GRIB_PARAM.values()) - set(out))
    if miss:
        raise ValueError(f"{path}: GRIB messages for {miss} not found")
    return out, la, lo


def forcing_source(cfg_get, src):
    """(format, forcing directory) for a LIS 'Met forcing sources' value: "NLDAS2 grib" uses the key `NLDAS2 forcing directory` (metforcing/nldas2),
    "NLDAS2 netcdf" the key `NLDAS-2.0 FORA forcing directory` (metforcing/nldas-2.0)."""
    if "grib" in src.lower():
        return "grib", cfg_get("NLDAS2 forcing directory")
    return "netcdf", cfg_get("NLDAS-2.0 FORA forcing directory")


_READ_LOCK = threading.Lock()      # netCDF-C and eccodes are not thread-safe. The read-ahead runs in worker processes, but NLDAS2.hourly falls back to reading in
                                   # the calling thread when the reader is behind (cold file cache), and run_mp calls it from several threads: those reads must not overlap
                                   # (without this the CLI died now and then with SIGSEGV/SIGBUS on the first run on a node, 2026-12-18).


def _read_hour(job):
    """Worker: one NLDAS-2 hourly file -> per-tile float32 values (None if the file does not exist: look-ahead past the run end)."""
    path, vars_, j, i, alt = job[:5]
    if not os.path.exists(path):
        return None
    with _READ_LOCK:
        return _read_hour_locked(job)


def _read_hour_locked(job):
    path, vars_, j, i, alt = job[:5]
    fmt = job[5] if len(job) > 5 else "netcdf"
    if fmt == "grib":
        fld = read_grib(path)[0]
        out = {v: fld[v][j, i].astype(f32) for v in vars_}
        if alt is not None:
            for v in ("Wind_E", "Wind_N", "Rainf"):
                out[v + "_alt"] = fld[v][alt[0], alt[1]].astype(f32)
        return out
    with nc.Dataset(path) as d:
        out = {v: np.array(d[v][0])[j, i].astype(f32) for v in vars_}
        if alt is not None:
            for v in ("Wind_E", "Wind_N", "Rainf"):
                out[v + "_alt"] = np.array(d[v][0])[alt[0], alt[1]].astype(f32)
    return out


class NLDAS2:
    LOOKAHEAD = 24
    VARS = ("Tair", "Qair", "PSurf", "Wind_E", "Wind_N", "LWdown", "SWdown", "Rainf")

    def __init__(self, root, lats, lons, extra=(), alt=None, fmt="netcdf", t_ref=None):
        """lats/lons: 1-D arrays (per tile) of domain-cell centers. fmt: \"netcdf\" (v020 files) or \"grib\" (v002 GRIB, as read by metforcing/nldas2); t_ref: a time whose file exists (grid read from it; default 2017-01-01). Uses LIS 'neighbor' rule (half rounds up).
        extra: additional file variables to read (e.g. 'CRainf_frac').
        alt: optional (lats, lons) of the domain cell whose GRID index equals the TILE index of each tile. Noah 2.7.1's noah271_f2t
        reads Wind_E, Wind_N and the precipitation-validity test at index t instead of tile_id; the values are returned as
        Wind_E_alt / Wind_N_alt (-9999 where undefined) and Rainf_valid_alt."""
        self.root = root
        self.fmt = fmt
        self.vars = tuple(self.VARS) + tuple(extra)
        self.lats = np.asarray(lats, f32); self.lons = np.asarray(lons, f32)
        t0 = t_ref or dt.datetime(2017, 1, 1, 0)
        if fmt == "grib":
            _, la, lo = read_grib(self._path(t0))
        else:
            with nc.Dataset(self._path(t0)) as d:
                la = np.array(d["lat"][:]); lo = np.array(d["lon"][:])
        # LIS 'neighbor' interpolation: nearest source cell, nint() (halves round up)
        self.j = np.floor((self.lats.astype(np.float64) - la[0]) / 0.125 + 0.5 + 1e-7).astype(int)
        self.i = np.floor((self.lons.astype(np.float64) - lo[0]) / 0.125 + 0.5 + 1e-7).astype(int)
        self.alt = alt
        self._cz = {}
        self.fcache = os.environ.get("LISJAX_FORCING_CACHE") or None     # optional: per-tile hourly forcing kept as one file per UTC day
        self.t_read = 0.0; self.t_lockwait = 0.0              # seconds in file reads (inside the lock) and waiting for the lock, summed over threads
        self._zone = _zone_of(self.lons)                      # time zone of each tile, once (same values as recomputing it every step)
        if alt is not None:
            alat = np.asarray(alt[0], f32); alon = np.asarray(alt[1], f32)
            self.aj = np.floor((alat.astype(np.float64) - la[0]) / 0.125 + 0.5 + 1e-7).astype(int)
            self.ai = np.floor((alon.astype(np.float64) - lo[0]) / 0.125 + 0.5 + 1e-7).astype(int)
        import hashlib                                         # the forcing cache is keyed by the source, the variables and the tile -> source-cell map (the files are assumed unchanged)
        _h = hashlib.sha1(repr((os.path.abspath(root), fmt, self.vars)).encode())
        for _a in (self.j, self.i) + ((self.aj, self.ai) if alt is not None else ()):
            _h.update(np.ascontiguousarray(_a).tobytes())
        self._digest = _h.hexdigest()[:16]
        self.cache = {}
        self._cv = threading.Condition()                     # at() may run in several threads (run_mp prefetch); the reader thread fills the cache
        self._reader = None; self._stop = False; self._err = None; self._next_t = None; self._max_req = dt.datetime(1900, 1, 1)
        self._ex = None
        self.nproc = int(os.environ.get("LISJAX_FORCING_PROCS", min(8, len(os.sched_getaffinity(0)))))

    def _path(self, t):
        ext = "002.grb" if self.fmt == "grib" else "020.nc"
        return f"{self.root}/{t.year}/{tu.doy(t):03d}/NLDAS_FORA0125_H.A{t:%Y%m%d}.{t:%H}00.{ext}"

    def hourly(self, t):
        """Hourly file values at the tiles. Files are read ahead by a dedicated thread (worker processes read, since netCDF-C is not thread-safe) so the
        callers, which may be several threads working on neighbouring hours, wait only if the reader is behind. Values are identical to a serial read."""
        if self.nproc <= 1:
            return self._hourly_serial(t)
        with self._cv:
            self._max_req = max(self._max_req, t)
            if self._reader is None:
                self._next_t = t
                self._reader = threading.Thread(target=self._read_ahead, daemon=True)
                self._reader.start()
            self._cv.notify_all()
            t0 = time.time()
            while t not in self.cache:
                if t < self._next_t:                      # already read once and no longer cached (evicted, or no such file): read just this hour
                    break
                if self._err is not None:
                    raise self._err
                self._cv.wait(0.5)
            self.t_lockwait += time.time() - t0
            r = self.cache.get(t)
        if r is None:
            r = _read_hour(self._job(t))
            if r is None:
                raise FileNotFoundError(self._path(t))
        return r

    KEEP = 16        # hours behind the newest request kept in the cache
    AHEAD = 40       # hours the reader runs ahead of the newest request

    def _day_cache_path(self, t):
        return f"{self.fcache}/{self._digest}/{t:%Y%m%d}.npz"

    def _day_from_cache(self, t):
        """24 hourly dicts of the UTC day starting at t from the forcing cache, or None."""
        p = self._day_cache_path(t)
        if not os.path.exists(p):
            return None
        try:
            with np.load(p) as z:
                arr = {k: z[k] for k in z.files}
            return [{k: v[h] for k, v in arr.items()} for h in range(24)]
        except Exception:                                     # unreadable (e.g. a partial copy): read the files instead
            return None

    def _day_to_cache(self, t, got):
        arr = {k: np.stack([g[k] for g in got]) for k in got[0]}
        p = self._day_cache_path(t); os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-4] + f".tmp{os.getpid()}.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, p)

    def _read_ahead(self):
        try:
            while not self._stop:
                with self._cv:
                    while not self._stop and self._next_t > self._max_req + dt.timedelta(hours=self.AHEAD):
                        self._cv.wait(0.5)
                    if self._stop:
                        return
                    t0 = self._next_t
                    if self.fcache:                                   # whole UTC days, so a day is one cache file
                        n = 24 - t0.hour
                    else:
                        n = self.LOOKAHEAD // 2
                    want = [t0 + dt.timedelta(hours=k) for k in range(n)]
                tr = time.time()
                day = None
                if self.fcache and n == 24:
                    day = self._day_from_cache(t0)
                if day is not None:
                    got = list(zip(want, day))
                else:
                    got = list(zip(want, self._pool().map(_read_hour, [self._job(w) for w in want])))
                    if self.fcache and n == 24 and all(r is not None for _, r in got):
                        self._day_to_cache(t0, [r for _, r in got])
                with self._cv:
                    self.t_read += time.time() - tr
                    for w, r in got:
                        if r is not None:
                            self.cache[w] = r
                    self._next_t = want[-1] + dt.timedelta(hours=1)
                    lo = self._max_req - dt.timedelta(hours=self.KEEP)
                    for k in [k for k in self.cache if k < lo]:
                        del self.cache[k]
                    self._cv.notify_all()
        except Exception as e:                                   # surface to the callers
            with self._cv:
                self._err = e
                self._cv.notify_all()

    def _hourly_serial(self, t):
        if t not in self.cache:
            r = _read_hour(self._job(t))
            if r is None:
                raise FileNotFoundError(self._path(t))
            while len(self.cache) > 3 * self.LOOKAHEAD:
                self.cache.pop(next(iter(self.cache)))
            self.cache[t] = r
        return self.cache[t]

    def _job(self, t):
        return (self._path(t), self.vars, self.j, self.i, None if self.alt is None else (self.aj, self.ai), self.fmt)

    def _pool(self):
        if self.nproc <= 1:
            return None
        if self._ex is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self._ex = ProcessPoolExecutor(self.nproc, mp_context=mp.get_context("spawn"))
        return self._ex

    def close(self):
        self._stop = True
        if self._reader is not None:
            with self._cv:
                self._cv.notify_all()
            self._reader.join(5)
        if self._ex is not None:
            self._ex.shutdown()
            self._ex = None

    def at(self, now):
        """Forcing for all tiles at LIS time `now` (a datetime at the end of the model step)."""
        t1 = now.replace(minute=0, second=0, microsecond=0)
        t2 = t1 + dt.timedelta(hours=1)
        a, b = self.hourly(t1), self.hourly(t2)
        span = (t2 - t1).total_seconds()
        wt1 = f32((t2 - now).total_seconds() / span); wt2 = f32(1.0) - wt1
        out = {k: a[k] * wt1 + b[k] * wt2 for k in ("Tair", "Qair", "PSurf", "Wind_E", "Wind_N", "LWdown")}
        if os.environ.get("LISJAX_ULP_TAIR"):                 # chaos test: air temperature moved by one float32 ulp (default off)
            out["Tair"] = np.nextafter(out["Tair"].astype(f32), f32(np.inf))
        gmt1, gmt2 = tu.gmt_hours(t1), tu.gmt_hours(t2)
        w1, w2, czb, cze = zterp1(self.lats, self.lons, gmt1, gmt2, tu.gmt_hours(now), tu.doy(now), self._zone, self._cz)
        sw = a["SWdown"] * w1 + b["SWdown"] * w2
        alt = (sw > a["SWdown"]) & (sw > b["SWdown"]) & ((czb < 0.1) | (cze < 0.1))
        sw = np.where(alt, a["SWdown"] * wt1 + b["SWdown"] * wt2, sw)
        out["SWdown"] = sw.astype(f32)
        out["Rainf"] = (b["Rainf"] / f32(3600.0)).astype(f32)
        if self.alt is not None:
            for v in ("Wind_E", "Wind_N"):
                ok = (a[v + "_alt"] != f32(-9999.0)) & (b[v + "_alt"] != f32(-9999.0))
                out[v + "_alt"] = np.where(ok, a[v + "_alt"] * wt1 + b[v + "_alt"] * wt2, f32(-9999.0)).astype(f32)
            out["Rainf_valid_alt"] = (b["Rainf_alt"] != f32(-9999.0))
        if "CRainf_frac" in b:
            out["CRainf_frac"] = b["CRainf_frac"]
        return out


class MERRA2:
    """MERRA-2 hourly (time-averaged, centered at hh:30) forcing as processed by LIS (lis/metforcing/merra2):
    T2M/QV2M/PS linear in time, SWGDN by zenith-angle interpolation between the bracketing hours, winds, LW and
    precipitation taken from the hour that started at or before `now`. Config options of the walkthrough-style
    run: lowest-model-level off, 2m wind off, uncorrected PRECTOT, no scaling/sampling."""

    def __init__(self, root, lats, lons):
        self.root = root
        self.lats = np.asarray(lats, f32); self.lons = np.asarray(lons, f32)
        self.j = np.rint((self.lats.astype(np.float64) + 90.0) / 0.5).astype(int)
        self.i = np.rint((self.lons.astype(np.float64) + 180.0) / 0.625).astype(int) % 576
        self.cache = {}

    def _prefix(self, y):
        return "MERRA2_100" if y <= 1991 else "MERRA2_200" if y <= 2000 else "MERRA2_300" if y <= 2010 else "MERRA2_400"

    def _path(self, d, coll):
        p = self._prefix(d.year)
        return f"{self.root}/{p}/Y{d.year}/M{d.month:02d}/{p}.tavg1_2d_{coll}_Nx.{d:%Y%m%d}.nc4"

    def day(self, d):
        """24 hourly fields (time-averaged, centers hh:30) for the tiles: dict name -> (24, ntile) float32."""
        if d not in self.cache:
            if len(self.cache) > 3:
                self.cache.pop(next(iter(self.cache)))
            out = {}
            for coll, names in (("slv", ("T2M", "QV2M", "U10M", "V10M", "PS")), ("flx", ("PRECTOT",)),
                                ("rad", ("SWGDN", "LWGAB"))):
                ds = nc.Dataset(self._path(d, coll))
                for n in names:
                    out[n] = np.array(ds[n][:, :, :])[:, self.j, self.i].astype(f32)
            self.cache[d] = out
        return self.cache[d]

    def hour_value(self, center):
        """Fields of the hour whose center is `center` (a datetime at hh:30)."""
        d = center.replace(hour=0, minute=0, second=0, microsecond=0)
        day = self.day(d)
        h = center.hour
        return {k: v[h] for k, v in day.items()}

    def at(self, now):
        t1 = now.replace(minute=30, second=0, microsecond=0)
        if t1 > now:
            t1 -= dt.timedelta(hours=1)
        t2 = t1 + dt.timedelta(hours=1)
        a, b = self.hour_value(t1), self.hour_value(t2)
        wt1 = f32((t2 - now).total_seconds() / 3600.0); wt2 = f32(1.0) - wt1
        gmt1, gmt2 = tu.gmt_hours(t1), tu.gmt_hours(t2)
        w1, w2, czb, cze = zterp1(self.lats, self.lons, gmt1, gmt2, tu.gmt_hours(now), tu.doy(now))
        sw = a["SWGDN"] * w1 + b["SWGDN"] * w2
        sw = np.where(sw > 1367.0, b["SWGDN"], sw)
        sw = np.where((sw < 0) & (sw > -0.00001), f32(0.0), sw)
        out = {"Tair": a["T2M"] * wt1 + b["T2M"] * wt2, "Qair": a["QV2M"] * wt1 + b["QV2M"] * wt2,
               "PSurf": a["PS"] * wt1 + b["PS"] * wt2, "Wind_E": a["U10M"], "Wind_N": a["V10M"],
               "LWdown": a["LWGAB"], "SWdown": sw.astype(f32), "Rainf": np.maximum(a["PRECTOT"], f32(0.0))}
        return out
