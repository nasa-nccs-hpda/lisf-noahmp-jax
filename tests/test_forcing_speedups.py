"""The forcing speed-ups (cached time-zone map, cached zenith angles of the hourly interval ends) must not change a single bit."""
import pytest
import numpy as np
from lisf_noahmp_jax.driver import forcing as fo

f32 = np.float32


def test_zterp1_cache_is_bitwise_identical_over_two_days():
    rng = np.random.default_rng(3)
    n = 3000
    lat = rng.uniform(-60, 70, n).astype(f32); lon = rng.uniform(-180, 180, n).astype(f32)    # also tiles near zone edges and the date line
    zone = fo._zone_of(lon); cache = {}
    for step in range(96):                                       # 30-minute steps over 2 days, day wrap at step 48
        hh = (step + 1) * 0.5
        h1 = int(hh) % 24; day = 100 + int(hh) // 24
        btime = float(h1); etime = float((h1 + 1) % 24); mb = float(hh % 24)
        ref = fo.zterp1(lat, lon, btime, etime, mb, day)
        got = fo.zterp1(lat, lon, btime, etime, mb, day, zone, cache)
        for a, b in zip(ref, got):
            assert a.tobytes() == b.tobytes()


def test_nldas2_read_ahead_matches_serial_read(tmp_path):
    """NLDAS2.at with the read-ahead thread and a worker pool (called from several threads, out of order) equals the serial read, byte for byte."""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    import netCDF4 as nc
    from lisf_noahmp_jax.driver import timeutil as tu
    ny = nx = 8
    la = (25.0625 + 0.125 * np.arange(ny)).astype(f32); lo = (-100.9375 + 0.125 * np.arange(nx)).astype(f32)
    rng = np.random.default_rng(5)
    t0 = dt.datetime(2008, 10, 1, 0)
    for h in range(72):
        t = t0 + dt.timedelta(hours=h)
        p = tmp_path / f"{t.year}/{tu.doy(t):03d}"; p.mkdir(parents=True, exist_ok=True)
        with nc.Dataset(p / f"NLDAS_FORA0125_H.A{t:%Y%m%d}.{t:%H}00.020.nc", "w") as d:
            d.createDimension("time", 1); d.createDimension("lat", ny); d.createDimension("lon", nx)
            d.createVariable("lat", "f4", ("lat",))[:] = la; d.createVariable("lon", "f4", ("lon",))[:] = lo
            for v in fo.NLDAS2.VARS:
                d.createVariable(v, "f4", ("time", "lat", "lon"))[:] = rng.uniform(1, 300, (1, ny, nx)).astype(f32)
    tl = la[rng.integers(0, ny, 50)] + 0.01; tn = lo[rng.integers(0, nx, 50)] + 0.01
    times = [t0 + dt.timedelta(minutes=30 * (k + 1)) for k in range(80)]
    import os
    os.environ["LISJAX_FORCING_PROCS"] = "1"
    ser = fo.NLDAS2(str(tmp_path), tl, tn, fmt="netcdf", t_ref=t0)
    ref = [ser.at(t) for t in times]
    os.environ["LISJAX_FORCING_PROCS"] = "3"
    os.environ["LISJAX_FORCING_CACHE"] = str(tmp_path / "fcache")
    for round_ in range(2):                         # the first round fills the per-day forcing cache, the second reads from it
        par = fo.NLDAS2(str(tmp_path), tl, tn, fmt="netcdf", t_ref=t0)
        try:
            with ThreadPoolExecutor(4) as ex:
                got = list(ex.map(par.at, times))
        finally:
            par.close()
        for r, g in zip(ref, got):
            for k in r:
                assert np.asarray(r[k]).tobytes() == np.asarray(g[k]).tobytes(), (round_, k)
        if round_ == 0:
            assert any(p.suffix == ".npz" for p in (tmp_path / "fcache").rglob("*")), "no day file was written"
    del os.environ["LISJAX_FORCING_CACHE"]


def test_shared_memory_writer_equals_direct_write(tmp_path, monkeypatch):
    """History files written through the shared-memory hand-off to several writer processes hold exactly the values write_hist writes directly."""
    import datetime as dt
    from types import SimpleNamespace
    import netCDF4 as nc
    from lisf_noahmp_jax.driver import run_mp
    from lisf_noahmp_jax.driver.asyncout import AsyncWriter
    nr, ncol, n = 30, 40, 500
    rng = np.random.default_rng(7)
    cells = rng.choice(nr * ncol, n, replace=False); rows, cols = np.divmod(cells, ncol)
    S = SimpleNamespace(nr=nr, nc=ncol, rows=rows, cols=cols, glat1d=np.linspace(25, 30, nr).astype(f32),
                        glon1d=np.linspace(-100, -90, ncol).astype(f32), sldpth=np.array([.1, .3, .6, 1.], f32))
    def mk(k):
        return ([(f"V{i}_inst", rng.random(n).astype(f32), False, ("u", "s", "l"), f"V{i}") for i in range(7)]
                + [("L_inst", [rng.random(n).astype(f32) for _ in range(4)], True, ("u", "s", "l"), "L")])
    fl = [mk(k) for k in range(6)]
    label = dt.datetime(2008, 10, 1, 1)
    for k, fields in enumerate(fl):
        run_mp.write_hist(str(tmp_path / f"d{k}.nc"), S, label, fields)
    monkeypatch.setenv("LISJAX_FORCING_PROCS", "4"); monkeypatch.setenv("LISJAX_WRITE_PROCS", "2")
    W = AsyncWriter()
    for k, fields in enumerate(fl):
        W.submit_fields(run_mp.write_hist, str(tmp_path / f"s{k}.nc"), S, label, fields)
    W.close()
    for k in range(len(fl)):
        with nc.Dataset(tmp_path / f"d{k}.nc") as a, nc.Dataset(tmp_path / f"s{k}.nc") as b:
            assert sorted(a.variables) == sorted(b.variables)
            for v in a.variables:
                assert np.array(a[v][:]).tobytes() == np.array(b[v][:]).tobytes(), v


def test_shared_memory_writer_from_several_threads(tmp_path, monkeypatch):
    """submit_fields is called from several assembly threads at once: every file is written, none lost to a race in the slot set-up."""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import netCDF4 as nc
    from lisf_noahmp_jax.driver import run_mp
    from lisf_noahmp_jax.driver.asyncout import AsyncWriter
    nr, ncol, n = 20, 30, 300
    rng = np.random.default_rng(11)
    cells = rng.choice(nr * ncol, n, replace=False); rows, cols = np.divmod(cells, ncol)
    S = SimpleNamespace(nr=nr, nc=ncol, rows=rows, cols=cols, glat1d=np.linspace(25, 30, nr).astype(f32),
                        glon1d=np.linspace(-100, -90, ncol).astype(f32), sldpth=np.array([.1, .3, .6, 1.], f32))
    fields = [(f"V{i}_inst", rng.random(n).astype(f32), False, ("u", "s", "l"), f"V{i}") for i in range(5)]
    monkeypatch.setenv("LISJAX_FORCING_PROCS", "4"); monkeypatch.setenv("LISJAX_WRITE_PROCS", "2")
    W = AsyncWriter()
    label = dt.datetime(2008, 10, 1, 1)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda k: W.submit_fields(run_mp.write_hist, str(tmp_path / f"t{k}.nc"), S, label, fields), range(24)))
    W.close()
    for k in range(24):
        with nc.Dataset(tmp_path / f"t{k}.nc") as d:
            assert np.array(d["V3_inst"][:]).shape == (nr, ncol)


def test_coszenith_equals_elementwise_double_precision_trig():
    """The day-wise evaluation of the zenith angle equals an element-wise one that rounds double-precision trig to single precision."""
    rng = np.random.default_rng(9)
    n = 4000
    lat = rng.uniform(-60, 70, n).astype(f32); lon = rng.uniform(-180, 180, n).astype(f32)
    zone = fo._zone_of(lon)
    lhour = rng.uniform(0, 23.9, n).astype(f32); jul = np.where(rng.random(n) < 0.5, 100, 99)
    sin_ = lambda x: np.sin(np.asarray(x, f32).astype(np.float64)).astype(f32)
    cos_ = lambda x: np.cos(np.asarray(x, f32).astype(np.float64)).astype(f32)
    PI = fo.PI
    gamma = f32(2) * PI * (jul - 1).astype(f32) / f32(365.0)
    dec = (f32(0.006918) - f32(0.399912) * cos_(gamma) + f32(0.070257) * sin_(gamma) - f32(0.006758) * cos_(f32(2) * gamma)
           + f32(0.000907) * sin_(f32(2) * gamma) - f32(0.002697) * cos_(f32(3) * gamma) + f32(0.00148) * sin_(f32(3) * gamma))
    et = (f32(0.000075) + f32(0.001868) * cos_(gamma) - f32(0.032077) * sin_(gamma) - f32(0.014615) * cos_(f32(2) * gamma)
          - f32(0.04089) * sin_(f32(2) * gamma)) * f32(229.18)
    ls = ((zone - 1) * 15 - 180).astype(f32)
    latime = lhour + f32(4.0) * (ls - lon) * f32(-1.0) / f32(60.0) + et / f32(60.0)
    latime = np.where(latime < 0, latime + f32(24), latime); latime = np.where(latime > 24, latime - f32(24), latime)
    omega = (latime - f32(12.0)) * f32(-15.0) * PI / f32(180.0)
    llat = lat * PI / f32(180.0)
    ref = np.minimum(np.maximum(f32(0.0), sin_(dec) * sin_(llat) + cos_(dec) * cos_(llat) * cos_(omega)), f32(1.0))
    got = fo._coszenith(lon, lat, lhour, zone, jul)
    assert ref.tobytes() == got.tobytes()


def test_libm_trig_within_a_few_ulp_of_the_fast_trig():
    ctypes_util = pytest.importorskip("ctypes.util")
    if not ctypes_util.find_library("m"):
        pytest.skip("no libm")
    sin_l, cos_l = fo._libm_trig()
    x = np.random.default_rng(2).uniform(-7, 7, 2000).astype(f32)
    for fast, slow in ((fo._sin32, sin_l), (fo._cos32, cos_l)):
        a, b = fast(x), slow(x)
        assert np.max(np.abs(a - b)) <= 2e-7 + 1e-7 * np.max(np.abs(a))        # at most a couple of ulp apart
