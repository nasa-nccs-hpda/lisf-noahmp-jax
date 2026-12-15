"""ERA5 forcing as LIS 7.8 reads it (lis/metforcing/era5: read_era5, get_era5, timeinterp_era5), for the tiles of a domain.

Files: <dir>/FORCING_YYYYMM.nc, one per month, 24*days+1 hourly records of the 340,819 land points of the 0.25 degree grid; the map `mapping.nc`
(G2P: grid cell -> land point, 0 = ocean). Per hour LIS builds Rainf = Rainf + Snowf and SWdown = DIR_SWdown + SCA_SWdown in single precision, interpolates
every field to the LIS grid (here: 'bilinear', LIS's bilinear_interp with the weights of bilinear_interp_input and the field positions of get_fieldpos,
all in single precision and in the same summation order), and in time as the NLDAS-2 reader does: linear between the bookend hours for temperature, humidity,
longwave, wind speed (Wind_E; Wind_N = 0) and pressure; SWdown by zenith-angle interpolation (zterp) with the 0.1 rule and the 1367 W m-2 cap; Rainf is the
value of the first bookend (it is a rate), floored at 0.
Not ported, refused: 'budget-bilinear' (conservative precipitation), 'neighbor', precipitation downscaling, tiles near the poles (polfixs), and tiles whose
four neighbours are not all land (LIS leaves such tiles undefined)."""
import datetime as dt
import os
import threading

import netCDF4 as nc
import numpy as np

from . import timeutil as tu
from .forcing import _zone_of, zterp1

f32 = np.float32
NCOLD, NROLD = 1440, 720
LAT1, LON1, LAT2, LON2, DLAT, DLON = f32(-89.875), f32(-179.875), f32(89.875), f32(179.875), f32(0.25), f32(0.25)   # gridDesc of init_era5
FILE_VARS = ("Tair", "Qair", "Wind", "PSurf", "Rainf", "Snowf", "DIR_SWdown", "SCA_SWdown", "LWdown")
SOLAR = f32(1367.0)                                                                                       # LIS_CONST_SOLAR


def field_pos(i, j):
    """get_fieldpos for the global 0.25 degree latitude/longitude grid (im = 1440 = 360/dlon, nscan = 0): index 1..im*jm, or 0 outside the grid.
    i, j: integer arrays (1-based). Longitude wraps; beyond the first/last row the row is mirrored and the longitude shifted by half the circle."""
    im, jm, ig = NCOLD, NROLD, NCOLD
    ii = (i - 1 + ig) % ig + 1
    jj = j.copy()
    dlat = np.float32(abs(LAT2 - LAT1) / f32(jm - 1))
    lo = (j <= 0); hi = (j >= jm + 1)
    shift = lambda m: (ii - 1 + ig // 2) % ig + 1
    a = lo & (abs(LAT1) > f32(90) - f32(0.25) * dlat); b = lo & ~a & (abs(LAT1) > f32(90) - f32(0.75) * dlat)
    c = hi & (abs(LAT2) > f32(90) - f32(0.25) * dlat); d = hi & ~c & (abs(LAT2) > f32(90) - f32(0.75) * dlat)
    jj = np.where(a, 2 - j, jj); jj = np.where(b, 1 - j, jj); jj = np.where(c, 2 * jm - j, jj); jj = np.where(d, 2 * jm + 1 - j, jj)
    ii = np.where(a | b | c | d, shift(None), ii)
    ok = (ii >= 1) & (ii <= im) & (jj >= 1) & (jj <= jm)
    return np.where(ok, ii + (jj - 1) * im, 0).astype(np.int64)


def bilinear_weights(rlat, rlon):
    """bilinear_interp_input + compute_grid_coord_latlon: (n11, n12, n21, n22, w11, w12, w21, w22), single precision weights, 0 = no source point."""
    rlat = np.asarray(rlat, f32); rlon = np.asarray(rlon, f32)
    if np.any(np.abs(rlat) > f32(89.0)):
        raise ValueError("ERA5 forcing: tiles within 1 degree of a pole need LIS's polfixs, which is not ported")
    xi = np.where(rlon > f32(180), f32(1) + (rlon - f32(360) - LON1) / DLON, f32(1) + (rlon - LON1) / DLON).astype(f32)
    yi = (f32(1) + (rlat - LAT1) / DLAT).astype(f32)
    xmax = f32(NCOLD + 2)                                 # im == nint(360/|dlon|): the grid is global in longitude
    ok = (xi >= 0) & (xi <= xmax) & (yi >= 0) & (yi <= f32(NROLD + 1))
    i1 = np.where(ok, xi, 1).astype(np.int64); j1 = np.where(ok, yi, 1).astype(np.int64)      # Fortran integer assignment truncates toward zero
    xf = (np.where(ok, xi, 1) - i1.astype(f32)).astype(f32); yf = (np.where(ok, yi, 1) - j1.astype(f32)).astype(f32)
    n11 = field_pos(i1, j1); n21 = field_pos(i1 + 1, j1); n12 = field_pos(i1, j1 + 1); n22 = field_pos(i1 + 1, j1 + 1)
    good = ok & (np.minimum(np.minimum(n11, n21), np.minimum(n12, n22)) > 0)
    one = f32(1)
    w11 = ((one - xf) * (one - yf)).astype(f32); w21 = (xf * (one - yf)).astype(f32)
    w12 = ((one - xf) * yf).astype(f32); w22 = (xf * yf).astype(f32)
    z = np.zeros_like(n11)
    return tuple(np.where(good, a, z) for a in (n11, n12, n21, n22)) + tuple(np.where(good, w, f32(0)) for w in (w11, w12, w21, w22))


def bilinear_apply(vals, lb, n11, n12, n21, n22, w11, w12, w21, w22):
    """bilinear_interp: sums in the order 11, 21, 12, 22, only neighbours whose source flag is set, accepted if the weight sum is >= 0.5.
    vals(src) and lb(src) are indexed by the field position (1-based, via a (N+1,) array with a dummy entry 0). Returns (values, defined)."""
    go = np.zeros(n11.shape, f32); wo = np.zeros(n11.shape, f32)
    for n, w in ((n11, w11), (n21, w21), (n12, w12), (n22, w22)):
        use = (n > 0) & lb[n]
        go = np.where(use, go + w * vals[n], go).astype(f32)
        wo = np.where(use, wo + w, wo).astype(f32)
    defined = wo >= f32(0.5)
    return np.where(defined, go / np.where(defined, wo, f32(1)), f32(-9999.0)).astype(f32), defined


class ERA5:
    def __init__(self, root, mapfile, lats, lons, interp="bilinear", **_):
        if str(interp).strip('"').lower() != "bilinear":
            raise ValueError(f"ERA5 forcing: spatial interpolation {interp!r} is not ported (only 'bilinear')")
        self.root = root
        self.lats = np.asarray(lats, f32); self.lons = np.asarray(lons, f32)
        with nc.Dataset(mapfile) as d:
            g2p = np.array(d["G2P"][:])                   # (NY, NX), 1-based land point or 0
        if g2p.shape != (NROLD, NCOLD):
            raise ValueError(f"ERA5 mapping file has shape {g2p.shape}, expected {(NROLD, NCOLD)}")
        self.g2p_flat = g2p.reshape(-1)                  # index k - 1 with k = c + (r - 1) * NCOLD, as LIS builds its input field
        (self.n11, self.n12, self.n21, self.n22, self.w11, self.w12, self.w21, self.w22) = bilinear_weights(self.lats, self.lons)
        self.lb = np.zeros(NCOLD * NROLD + 1, bool); self.lb[1:] = self.g2p_flat > 0
        # land points that any tile needs, read from the files
        need = np.unique(np.concatenate([self.g2p_flat[n[n > 0] - 1] for n in (self.n11, self.n12, self.n21, self.n22)]))
        need = need[need > 0]
        self.pts = (need - 1).astype(np.int64)            # 0-based positions in Number_of_points, sorted
        self.pos = np.full(NCOLD * NROLD + 1, -1, np.int64)  # field position -> column in the subset (-1 for none)
        for n in (self.n11, self.n12, self.n21, self.n22):
            m = n > 0
            self.pos[n[m]] = np.searchsorted(self.pts, self.g2p_flat[n[m] - 1] - 1)
        self.cache = {}
        self._lock = threading.Lock()
        self._zone = _zone_of(self.lons); self._cz = {}
        self.t_read = 0.0; self.t_lockwait = 0.0
        # tiles LIS would leave undefined
        probe = np.zeros(NCOLD * NROLD + 1, f32)
        _, defined = bilinear_apply(probe, self.lb, self.n11, self.n12, self.n21, self.n22, self.w11, self.w12, self.w21, self.w22)
        if not defined.all():
            raise ValueError(f"ERA5 forcing: {int((~defined).sum())} tile(s) have fewer than half of their bilinear weight on land points; LIS leaves them undefined")

    def _path(self, t):
        return f"{self.root}/FORCING_{t.year}{t.month:02d}.nc"

    def _hours(self, t0):
        """Records of the UTC day of t0 (hour 0..23), each already interpolated to the tiles, in single precision: dict hour -> dict name -> (ntile,)."""
        p = self._path(t0)
        r0 = (t0.day - 1) * 24
        with nc.Dataset(p) as d:
            nrec = d.dimensions["time"].size
            r1 = min(r0 + 24, nrec)
            raw = {v: np.asarray(d[v][r0:r1, self.pts]).astype(f32) for v in FILE_VARS}        # double in the file, single in LIS
        rain = (raw["Rainf"] + raw["Snowf"]).astype(f32); swd = (raw["DIR_SWdown"] + raw["SCA_SWdown"]).astype(f32)
        fields = {"Tair": raw["Tair"], "Qair": raw["Qair"], "PSurf": raw["PSurf"], "Wind": raw["Wind"], "LWdown": raw["LWdown"], "Rainf": rain, "SWdown": swd}
        out = {}
        for h in range(r1 - r0):
            rec = {}
            for k, a in fields.items():
                src = np.zeros(NCOLD * NROLD + 1, f32)
                m = self.pos >= 0
                src[m] = a[h][self.pos[m]]
                rec[k], _ = bilinear_apply(src, self.lb, self.n11, self.n12, self.n21, self.n22, self.w11, self.w12, self.w21, self.w22)
            out[h] = rec
        return out

    def hourly(self, t):
        """Interpolated fields of the hour t (a datetime on the hour)."""
        key = t
        with self._lock:
            if key not in self.cache:
                day0 = t.replace(hour=0, minute=0, second=0, microsecond=0)
                for h, rec in self._hours(day0).items():
                    self.cache[day0 + dt.timedelta(hours=h)] = rec
                while len(self.cache) > 96:
                    self.cache.pop(next(iter(self.cache)))
            return self.cache[key]

    def close(self):
        pass

    def at(self, now):
        """Forcing for all tiles at LIS time `now`: dict Tair, Qair, PSurf, Wind_E, Wind_N, LWdown, SWdown, Rainf (single precision)."""
        t1 = now.replace(minute=0, second=0, microsecond=0)
        t2 = t1 + dt.timedelta(hours=1)
        a, b = self.hourly(t1), self.hourly(t2)
        span = (t2 - t1).total_seconds()
        wt1 = f32((t2 - now).total_seconds() / span); wt2 = f32(1.0) - wt1
        out = {k: a[k] * wt1 + b[k] * wt2 for k in ("Tair", "Qair", "PSurf", "LWdown")}
        out["Wind_E"] = a["Wind"] * wt1 + b["Wind"] * wt2
        out["Wind_N"] = np.zeros_like(out["Wind_E"])
        gmt1, gmt2 = tu.gmt_hours(t1), tu.gmt_hours(t2)
        w1, w2, czb, cze = zterp1(self.lats, self.lons, gmt1, gmt2, tu.gmt_hours(now), tu.doy(now), self._zone, self._cz)
        sw = a["SWdown"] * w1 + b["SWdown"] * w2
        alt = (sw > a["SWdown"]) & (sw > b["SWdown"]) & ((czb < 0.1) | (cze < 0.1))
        sw = np.where(alt, a["SWdown"] * wt1 + b["SWdown"] * wt2, sw).astype(f32)
        sw = np.where(sw > SOLAR, SOLAR, sw)                                           # LIS warns and sets the forcing to LIS_CONST_SOLAR
        bad = (sw < 0) & (sw <= f32(-0.00001))
        if bad.any():
            raise ValueError("ERA5 forcing: negative shortwave below -1e-5 (LIS stops here)")
        out["SWdown"] = np.where(sw < 0, f32(0), sw).astype(f32)
        out["Rainf"] = np.maximum(a["Rainf"], f32(0)).astype(f32)                       # first bookend, a rate; floored at 0
        return {k: np.asarray(v, f32) for k, v in out.items()}
