"""Compare two LIS history trees file by file: raw bytes first, then for files that differ the per-variable differences.
usage: compare_hist.py dirA dirB label     (prints a summary; A = reference, B = other)"""
import sys, os, glob, filecmp
import numpy as np
from netCDF4 import Dataset
A, B, label = sys.argv[1:4]
fa = sorted(glob.glob(os.path.join(A, "SURFACEMODEL", "*", "LIS_HIST_*.nc")))
n = len(fa); same = 0; diff = []; missing = 0
for a in fa:
    b = os.path.join(B, os.path.relpath(a, A))
    if not os.path.exists(b): missing += 1; continue
    if filecmp.cmp(a, b, shallow=False): same += 1
    else: diff.append((a, b))
print(f"COMPARE {label} vs HEAD: files {n}, byte-identical {same}, differing {len(diff)}, missing {missing}")
stats = {}
for a, b in diff:
    with Dataset(a) as da, Dataset(b) as db:
        for v in da.variables:
            if v not in db.variables or da[v].dtype.kind != "f": continue
            x = np.ma.filled(da[v][:].astype(np.float64), np.nan); y = np.ma.filled(db[v][:].astype(np.float64), np.nan)
            d = np.abs(x - y); d = d[np.isfinite(d)]
            if d.size == 0 or d.max() == 0: continue
            rng = np.nanmax(np.abs(x)) - np.nanmin(np.abs(x)) or 1.0
            s = stats.setdefault(v, [0, 0.0, 0.0, 0.0]); s[0] += 1
            s[1] = max(s[1], float(d.max())); s[2] = max(s[2], float(d.max() / rng)); s[3] = max(s[3], float(np.percentile(d, 99) / rng))
print(f"  variables with any difference: {len(stats)} ; columns: files-with-diff, max abs, max rel-to-range, worst per-file p99 rel-to-range")
for v, s in sorted(stats.items(), key=lambda kv: -kv[1][2])[:25]:
    print(f"  {v:28s} {s[0]:5d}  {s[1]:.3e}  {s[2]:.3e}  {s[3]:.3e}")
