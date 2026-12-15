"""Compare two LDT parameter files (LDT's lis_input.nc and the Python one): per variable, raw-bytes equality, otherwise the maximum absolute and relative difference.
usage: python ldt_check.py <ldt_file.nc> <python_file.nc>"""
import sys
import netCDF4 as nc
import numpy as np

a, b = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2])
ka, kb = set(a.variables), set(b.variables)
print(f"variables: LDT {len(ka)}, Python {len(kb)}; only in LDT: {sorted(ka - kb)}; only in Python: {sorted(kb - ka)}")
nd = 0
for k in sorted(ka & kb):
    x = np.ma.filled(a[k][:], np.nan) if np.ma.isMaskedArray(a[k][:]) else np.asarray(a[k][:])
    y = np.ma.filled(b[k][:], np.nan) if np.ma.isMaskedArray(b[k][:]) else np.asarray(b[k][:])
    if x.shape == y.shape and np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes():
        continue
    nd += 1
    if x.shape != y.shape:
        print(f"DIFF {k}: shapes {x.shape} vs {y.shape}"); continue
    d = np.abs(x.astype(float) - y.astype(float)); rel = d / np.maximum(np.abs(x.astype(float)), 1e-30)
    print(f"DIFF {k}: {int(np.count_nonzero(d))} of {d.size} values differ; max abs {np.nanmax(d):.3e}, max rel {np.nanmax(rel):.3e}")
print(f"compared {len(ka & kb)} shared variables: {len(ka & kb) - nd} bit-identical, {nd} differ")
