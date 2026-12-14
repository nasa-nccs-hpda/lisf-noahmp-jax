"""Bitwise comparison of two directories of LIS history files (HDF5-based netCDF4), with a positive control.

usage: python -I h5_bitwise_compare.py <run_a_dir> <run_b_dir>
Each dir holds SURFACEMODEL/<yyyymm>/*.nc. Raw bytes of every variable are compared;
header attributes (the creation timestamp) are ignored. The control compares two
different hours of run A and must find differences, else the method is not trusted.
Requires numpy and h5py.
"""
import sys, glob, os, h5py, numpy as np
A_DIR, B_DIR = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
def vars_of(path):
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]
        f.visititems(visit)
    return out
def cmp(a, b):
    """return (n_vars, names of variables whose raw bytes differ, names missing on one side)"""
    A, B = vars_of(a), vars_of(b)
    missing = sorted(set(A) ^ set(B))
    diff = [k for k in sorted(set(A) & set(B))
            if A[k].shape != B[k].shape or np.ascontiguousarray(A[k]).tobytes() != np.ascontiguousarray(B[k]).tobytes()]
    return len(set(A) & set(B)), diff, missing
files = sorted(glob.glob(A_DIR + "/SURFACEMODEL/*/*.nc"))
# positive control: two different hours of run A must differ in some variable
i, j = (2, 11) if len(files) > 11 else (0, len(files) - 1)
if len(files) < 2:
    print("CONTROL skipped: fewer than 2 files"); nv, d, m = 0, [None], []
else:
    nv, d, m = cmp(files[i], files[j])
    print(f"CONTROL file {i} vs {j}: {nv} variables, {len(d)} differ (must be > 0)")
    assert len(d) > 0, "control failed"
tot_diff = 0; nfiles = 0; nvars = None
for f in files:
    g = B_DIR + f[len(A_DIR):]
    nv, d, m = cmp(f, g); nfiles += 1; nvars = nv
    if d or m:
        tot_diff += 1; print("DIFF", os.path.basename(f), "differing:", d[:8], "missing:", m[:5])
print(f"files compared: {nfiles}; variables per file: {nvars}; files with any variable differing: {tot_diff}")
