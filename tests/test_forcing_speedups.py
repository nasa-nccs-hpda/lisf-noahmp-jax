"""The forcing speed-ups (cached time-zone map, cached zenith angles of the hourly interval ends) must not change a single bit."""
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
