"""Summarise the differences between two directories of LIS history files (Fortran reference vs this port) for tables and plots.

    python tools/compare/diff_summary.py REF_DIR NEW_DIR OUT.npz [--snap YYYYMMDDHH]

Reads REF_DIR/SURFACEMODEL/*/LIS_HIST_*.nc and the same file names under NEW_DIR; memory-light (a histogram, not every value), so it
handles months of hourly output. For every variable present in both: p50/p99/max of |new - ref| and the share of bit-identical values
(percentiles from a histogram with 40 bins per decade: within 6%), the per-tile maximum over the whole run (a map), the p99 and max per
file (a time series), and, at --snap time, the reference and new fields of SWE, soil temperature, Qle and Qh. plot_diff.py draws them."""
import argparse, glob, os, re, sys
import numpy as np
import netCDF4 as nc

EDGES = 10.0 ** np.arange(-16, 4.0001, 1.0 / 40)          # |diff| histogram bin edges
MAPVARS = ["SWE_inst", "SoilTemp_inst", "SoilMoist_inst", "Qle_inst", "Qh_inst", "Qg_inst", "SnowDepth_inst", "Swnet_inst", "Lwnet_inst"]
SNAPVARS = ["SWE_inst", "SoilTemp_inst", "Qle_inst", "Qh_inst"]


def fld(ds, v):
    return np.ma.filled(ds[v][:].astype(np.float64), np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("new"); ap.add_argument("out"); ap.add_argument("--snap", default=None)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.ref, "SURFACEMODEL", "*", "LIS_HIST_*.nc")))
    pairs = [(f, os.path.join(a.new, os.path.relpath(f, a.ref))) for f in files]
    pairs = [(f, g) for f, g in pairs if os.path.exists(g)]
    if not pairs:
        sys.exit("no common history files")
    with nc.Dataset(pairs[0][0]) as A, nc.Dataset(pairs[0][1]) as B:
        common = [v for v in A.variables if v in B.variables and v not in ("lat", "lon", "time") and A[v].ndim >= 2]
        lat, lon = np.array(A["lat"][:]), np.array(A["lon"][:])
    H = {v: np.zeros(len(EDGES) + 1, np.int64) for v in common}      # counts of |diff| per bin (index 0: below 1e-16 and not zero)
    Z = {v: 0 for v in common}; N = {v: 0 for v in common}; MX = {v: 0.0 for v in common}; NANNEW = {v: 0 for v in common}; RMAX = {v: -np.inf for v in common}; RMIN = {v: np.inf for v in common}
    TILE = {}; P99 = {v: [] for v in common}; MAXT = {v: [] for v in common}; times = []; snap = {}
    for k, (f, g) in enumerate(pairs):
        label = re.search(r"LIS_HIST_(\d{12})", f).group(1); times.append(label)
        with nc.Dataset(f) as A, nc.Dataset(g) as B:
            for v in common:
                x, y = fld(A, v), fld(B, v)
                if x.shape != y.shape:
                    continue
                NANNEW[v] += int((np.isnan(y) & ~np.isnan(x)).sum())
                e = np.abs(x - y); ok = np.isfinite(e)
                ev = e[ok]
                if ev.size == 0:
                    P99[v].append(np.nan); MAXT[v].append(np.nan); continue
                Z[v] += int((ev == 0).sum()); N[v] += ev.size; MX[v] = max(MX[v], float(ev.max()))
                nz = ev[ev > 0]
                H[v] += np.bincount(np.searchsorted(EDGES, nz), minlength=len(EDGES) + 1)[: len(EDGES) + 1]
                xr = x[np.isfinite(x)]; RMAX[v] = max(RMAX[v], float(xr.max())); RMIN[v] = min(RMIN[v], float(xr.min()))
                P99[v].append(float(np.percentile(ev, 99))); MAXT[v].append(float(ev.max()))
                if v in MAPVARS:
                    m = np.where(ok, e, 0.0); m = m.max(axis=0) if m.ndim == 3 else m
                    TILE[v] = np.maximum(TILE[v], m) if v in TILE else m
                if a.snap and label.startswith(a.snap) and v in SNAPVARS:
                    xs, ys = (x[0], y[0]) if x.ndim == 3 else (x, y)
                    snap[v + "__ref"], snap[v + "__new"] = xs.astype(np.float32), ys.astype(np.float32)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(pairs)} file pairs", flush=True)
    out = dict(times=np.array(times), lat=lat, lon=lon, common=np.array(common), edges=EDGES)
    for v in common:
        out[v + "__hist"] = H[v]; out[v + "__stats"] = np.array([Z[v], N[v], MX[v], NANNEW[v], RMIN[v], RMAX[v]], np.float64)
        out[v + "__p99ts"] = np.array(P99[v]); out[v + "__maxts"] = np.array(MAXT[v])
        if v in TILE:
            out[v + "__tilemax"] = TILE[v].astype(np.float32)
    out.update(snap)
    np.savez_compressed(a.out, **out)
    print(f"{len(pairs)} history file pairs ({a.ref} vs {a.new})")
    print(f"{'variable':18s} {'range':>10s} {'p50':>10s} {'p99':>10s} {'max':>10s} {'bitwise%':>9s}  NaN only in new")
    mid = np.sqrt(EDGES[:-1] * EDGES[1:])
    for v in common:
        z, n, mx, nn, lo, hi = out[v + "__stats"]
        if n == 0:
            continue
        cum = z + H[v][0] + np.cumsum(H[v][1: len(EDGES)])
        pct = lambda q: 0.0 if q * n <= z else float(mid[min(np.searchsorted(cum, q * n), len(mid) - 1)])
        print(f"{v:18s} {hi - lo:10.3g} {pct(0.5):10.2e} {pct(0.99):10.2e} {mx:10.2e} {100 * z / n:9.2f}  {int(nn)}")


if __name__ == "__main__":
    main()
