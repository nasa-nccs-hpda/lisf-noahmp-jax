"""Per-variable difference table between two directories of LIS history files (HDF5-based netCDF4), by variable name. Needs numpy and h5py only.

usage: python -I h5_diff_table.py <ref_dir> <new_dir> [SURFACEMODEL|ROUTING]      (the sub directory defaults to SURFACEMODEL)
Prints, for every variable in both: range of the reference, p50, p99 and max of |new - ref| over the cells defined in both (not -9999), the share of cells that are
bit-identical, and the number of cells defined in the reference but not in the new run. Variables present in only one side are listed once at the end."""
import sys, glob, os
import h5py
import numpy as np

ref, new = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
sub = sys.argv[3] if len(sys.argv) > 3 else "SURFACEMODEL"
files = sorted(glob.glob(f"{ref}/{sub}/*/LIS_HIST_*.nc"))
acc = {}; only_ref = set(); only_new = set(); n = 0


def rd(p):
    o = {}
    with h5py.File(p, "r") as f:
        f.visititems(lambda k, x: o.__setitem__(k, x[()]) if isinstance(x, h5py.Dataset) else None)
    return o


for f in files:
    g = f.replace(ref, new, 1)
    if not os.path.exists(g):
        continue
    A, B = rd(f), rd(g); n += 1
    only_ref |= set(A) - set(B); only_new |= set(B) - set(A)
    for v in sorted(set(A) & set(B)):
        if v in ("lat", "lon", "time") or A[v].ndim < 2 or v.endswith("_profiles"):
            continue
        x, y = A[v].astype(np.float64).ravel(), B[v].astype(np.float64).ravel()
        okx, oky = x > -9990.0, y > -9990.0
        both = okx & oky
        d = np.abs(x[both] - y[both])
        s = acc.setdefault(v, dict(e=[], rmin=np.inf, rmax=-np.inf, same=0, cells=0, missing=0))
        s["e"].append(d); s["same"] += int((x[both] == y[both]).sum()); s["cells"] += int(both.sum()); s["missing"] += int((okx & ~oky).sum())
        if okx.any():
            s["rmin"] = min(s["rmin"], float(x[okx].min())); s["rmax"] = max(s["rmax"], float(x[okx].max()))
print(f"{n} file pairs ({ref}/{sub} vs {new}/{sub})")
print(f"{'variable':22s} {'range':>10s} {'p50':>10s} {'p99':>10s} {'max':>10s} {'bitwise%':>9s} {'missing':>8s}")
for v, s in acc.items():
    e = np.concatenate(s["e"]) if s["e"] else np.zeros(1)
    if e.size == 0:
        print(f"{v:22s} no cell defined in both"); continue
    q = np.percentile(e, [50, 99, 100]); rng = s["rmax"] - s["rmin"] if np.isfinite(s["rmin"]) else float("nan")
    print(f"{v:22s} {rng:10.3g} {q[0]:10.2e} {q[1]:10.2e} {q[2]:10.2e} {100.0 * s['same'] / max(s['cells'], 1):9.2f} {s['missing']:8d}")
print("only in the reference:", sorted(only_ref)); print("only in the new run:", sorted(only_new))
