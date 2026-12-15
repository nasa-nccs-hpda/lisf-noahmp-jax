"""ERA5 forcing reader (driver/era5.py) on a synthetic file and mapping: the LIS bilinear weights and field positions, the combination of the fields,
the record indexing, the time interpolation and the refusals. The comparison with the real LIS 7.8 ERA5 reader is a Discover run (docs/reports/ERA5_*.md)."""
import datetime as dt

import netCDF4 as nc
import numpy as np
import pytest

from lisf_noahmp_jax.driver import era5

f32 = np.float32
R0, R1, C0, C1 = 495, 514, 320, 339           # rows/columns (1-based) of the land block: lat 33.6 to 38.4, lon -100.1 to -95.4


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    d = tmp_path_factory.mktemp("era5")
    nr, nc_ = era5.NROLD, era5.NCOLD
    g2p = np.zeros((nr, nc_), np.int32)
    k = 0
    pts = []
    for r in range(R0, R1 + 1):
        for c in range(C0, C1 + 1):
            k += 1; g2p[r - 1, c - 1] = k; pts.append((r, c))
    with nc.Dataset(d / "mapping.nc", "w") as m:
        m.createDimension("NY", nr); m.createDimension("NX", nc_)
        m.createVariable("G2P", "i4", ("NY", "NX"))[:] = g2p
    rng = np.random.default_rng(1)
    npt = k
    data = {}
    with nc.Dataset(d / "FORCING_200801.nc", "w") as f:
        f.createDimension("time", 745); f.createDimension("Number_of_points", npt)
        for v, lo, hi in (("Tair", 250, 300), ("Qair", 1e-3, 1e-2), ("Wind", 0.5, 10), ("PSurf", 9e4, 1e5), ("Rainf", 0, 1e-4), ("Snowf", 0, 1e-5),
                          ("DIR_SWdown", 0, 700), ("SCA_SWdown", 0, 200), ("LWdown", 250, 400)):
            a = rng.uniform(lo, hi, (745, npt)); data[v] = a
            f.createVariable(v, "f8", ("time", "Number_of_points"))[:] = a
    lat = (36.0 + 0.125 * rng.uniform(-8, 8, 40)).astype(f32); lon = (-97.5 + 0.125 * rng.uniform(-8, 8, 40)).astype(f32)
    return dict(dir=str(d), map=str(d / "mapping.nc"), data=data, lat=lat, lon=lon, pts=pts)


def test_field_pos_wraps_and_mirrors():
    i = np.array([0, 1441, 1, 5, 5, 5]); j = np.array([5, 5, 0, 0, 721, 3])
    p = era5.field_pos(i, j)
    assert p[0] == 1440 + 4 * 1440 and p[1] == 1 + 4 * 1440                 # longitude wraps
    assert p[2] == ((1 - 1 + 720) % 1440 + 1) + (1 - 1) * 1440             # j = 0: row 1, longitude shifted by half the circle
    assert p[4] == ((5 - 1 + 720) % 1440 + 1) + (720 - 1) * 1440           # j = 721: row 720
    assert p[5] == 5 + 2 * 1440


def test_bilinear_weights_against_float64(case):
    n11, n12, n21, n22, w11, w12, w21, w22 = era5.bilinear_weights(case["lat"], case["lon"])
    assert np.allclose(w11 + w12 + w21 + w22, 1.0, atol=2e-7)
    x = 1 + (case["lon"].astype(np.float64) + 179.875) / 0.25; y = 1 + (case["lat"].astype(np.float64) + 89.875) / 0.25
    i1 = np.floor(x).astype(int); j1 = np.floor(y).astype(int)
    assert (n11 == i1 + (j1 - 1) * 1440).all() and (n21 == i1 + 1 + (j1 - 1) * 1440).all() and (n22 == i1 + 1 + j1 * 1440).all()
    # single-precision grid coordinates near 700 are spaced 6e-5 apart, so the weights are only that close to the double-precision ones
    assert np.allclose(w11, (1 - (x - i1)) * (1 - (y - j1)), atol=3e-4) and np.allclose(w22, (x - i1) * (y - j1), atol=3e-4)


def test_reader_matches_independent_bilinear_and_combines_fields(case):
    F = era5.ERA5(case["dir"], case["map"], case["lat"], case["lon"])
    now = dt.datetime(2008, 1, 3, 5, 0)                                     # on the hour: the value of that hour (weights 1 and 0)
    o = F.at(now)
    rec = (3 - 1) * 24 + 5
    x = 1 + (case["lon"].astype(np.float64) + 179.875) / 0.25; y = 1 + (case["lat"].astype(np.float64) + 89.875) / 0.25
    i1 = np.floor(x).astype(int); j1 = np.floor(y).astype(int); xf = x - i1; yf = y - j1
    pos = {p: k for k, p in enumerate(case["pts"])}

    def interp(arr):
        g = lambda i, j: arr[rec, [pos[(jj, ii)] for ii, jj in zip(i, j)]]
        return (1 - xf) * (1 - yf) * g(i1, j1) + xf * (1 - yf) * g(i1 + 1, j1) + (1 - xf) * yf * g(i1, j1 + 1) + xf * yf * g(i1 + 1, j1 + 1)
    D = case["data"]
    assert np.allclose(o["Tair"], interp(D["Tair"]), rtol=1e-4)
    assert np.allclose(o["Wind_E"], interp(D["Wind"]), rtol=1e-4) and (o["Wind_N"] == 0).all()
    assert np.allclose(o["Rainf"], interp(D["Rainf"] + D["Snowf"]), rtol=5e-4)
    assert all(v.dtype == f32 for v in o.values())


def test_time_interpolation_and_record_index(case):
    F = era5.ERA5(case["dir"], case["map"], case["lat"], case["lon"])
    a = F.at(dt.datetime(2008, 1, 3, 5, 0)); b = F.at(dt.datetime(2008, 1, 3, 6, 0)); m = F.at(dt.datetime(2008, 1, 3, 5, 15))
    assert np.allclose(m["Tair"], 0.75 * a["Tair"] + 0.25 * b["Tair"], rtol=1e-6)         # weights (6:00 - now)/1 h = 0.75
    assert (m["Rainf"] == a["Rainf"]).all()                                                  # the rate of the first bookend
    assert np.allclose(m["PSurf"], 0.75 * a["PSurf"] + 0.25 * b["PSurf"], rtol=1e-6)
    assert (m["SWdown"] >= 0).all() and (m["SWdown"] <= 1367).all()


def test_refusals(case):
    with pytest.raises(ValueError, match="budget-bilinear"):
        era5.ERA5(case["dir"], case["map"], case["lat"], case["lon"], interp="budget-bilinear")
    with pytest.raises(ValueError, match="polfixs"):
        era5.bilinear_weights(np.array([89.9], f32), np.array([10.0], f32))
    ocean = (np.array([0.0], f32), np.array([-30.0], f32))
    with pytest.raises(ValueError, match="undefined"):
        era5.ERA5(case["dir"], case["map"], *ocean)                                          # outside the synthetic land block
