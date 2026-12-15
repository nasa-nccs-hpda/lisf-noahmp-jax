"""R's request (2026-12): routines named like the Fortran modules. The split must not change a bit: the new SurfaceAlbedo chain against the frozen
pre-split `albedo` (tests/legacy_albedo.py), under jit and vmap as the driver runs them, for both snow albedo options and random inputs."""
import os
import numpy as np
import pytest
import jax, jax.numpy as jnp

from lisf_noahmp_jax.physics import noahmp50_jax as nm
import legacy_albedo as legacy

F32 = np.float32


def test_fortran_module_names_exist():
    for n in ("SnowAgingBats", "SnowAlbedoBats", "SnowAlbedoClass", "GroundAlbedo", "SurfaceAlbedo"):
        assert callable(getattr(nm, n)), n
    assert nm.albedo is nm.SurfaceAlbedo          # the old name stays, for the radiation routine and the replay tools


def _inputs(n, seed):
    r = np.random.default_rng(seed)
    u = lambda lo, hi: r.uniform(lo, hi, n).astype(F32)
    P = dict(RHOL=np.tile(np.array([0.07, 0.35], F32), (n, 1)), RHOS=np.tile(np.array([0.16, 0.39], F32), (n, 1)),
             TAUL=np.tile(np.array([0.07, 0.10], F32), (n, 1)), TAUS=np.tile(np.array([0.001, 0.001], F32), (n, 1)),
             ALBSAT=np.tile(np.array([0.15, 0.30], F32), (n, 1)), ALBDRY=np.tile(np.array([0.27, 0.45], F32), (n, 1)),
             SWEMX=np.full(n, 1.0, F32), MNSNALB=np.full(n, 0.55, F32), MXSNALB=np.full(n, 0.84, F32), sndecayexp=np.full(n, 0.01, F32),
             BETADS=np.full(n, 0.5, F32), BETAIS=np.full(n, 0.5, F32), HVB=np.full(n, 0.5, F32), HVT=np.full(n, 20.0, F32),
             OMEGAS=np.tile(np.array([0.8, 0.4], F32), (n, 1)), RC=np.full(n, 1.2, F32), XL=np.full(n, 0.01, F32))
    x = dict(cosz=u(-0.1, 1.0), elai=u(0, 6), esai=u(0, 1), tg=u(240, 300), tv=u(240, 300), fsno=u(0, 1), fwet=u(0, 1), smc1=u(0.05, 0.45),
             sneqvo=u(0, 100), sneqv=u(0, 120), qsnow=np.where(r.random(n) < 0.5, 0, u(0, 5e-4)).astype(F32), fveg=u(0, 1),
             albold=u(0.4, 0.85), tauss=u(0, 5))
    x["sneqv"] = np.where(r.random(n) < 0.1, 0, x["sneqv"]).astype(F32)
    return P, x


@pytest.mark.parametrize("alb", [1, 2])
def test_split_albedo_is_bitwise_identical(alb):
    P, x = _inputs(4000, 7 + alb)
    # the optical parameters of the canopy are per call arrays of 2 bands (as P rows)
    o = {"alb": alb, "rad": 3, "dveg": 4, "crop": 0}
    args = lambda f: jax.jit(jax.vmap(lambda P_, x_: f(P_, o, 1800.0, x_["cosz"], x_["elai"], x_["esai"], x_["tg"], x_["tv"], x_["fsno"], x_["fwet"],
                                                       x_["smc1"], x_["sneqvo"], x_["sneqv"], x_["qsnow"], x_["fveg"], x_["albold"], x_["tauss"])))
    new = args(nm.SurfaceAlbedo)({k: jnp.asarray(v) for k, v in P.items()}, {k: jnp.asarray(v) for k, v in x.items()})
    old = args(legacy.albedo_before_split)({k: jnp.asarray(v) for k, v in P.items()}, {k: jnp.asarray(v) for k, v in x.items()})
    fl = lambda t: [np.asarray(a) for a in jax.tree_util.tree_leaves(t)]
    n_new, n_old = fl(new), fl(old)
    assert len(n_new) == len(n_old) and n_new
    assert all(np.isfinite(a).all() for a in n_old), "the synthetic inputs must give finite outputs, or the comparison means nothing"
    for a, b in zip(n_new, n_old):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("tksno", [1, 2, 3, 4, 5])
def test_split_thermal_property_is_bitwise_identical(tksno):
    import legacy_thermoprop as lt
    n = 3000; r = np.random.default_rng(100 + tksno)
    u = lambda lo, hi, *sh: r.uniform(lo, hi, (n,) + sh).astype(F32)
    P = dict(SMCMAX=np.tile(np.array([0.4, 0.42, 0.44, 0.46], F32), (n, 1)), CSOIL=np.full(n, 2.0e6, F32), URBAN_FLAG=np.where(r.random(n) < 0.1, 1.0, 0.0).astype(F32),
             QUARTZ=np.tile(np.array([0.4, 0.35, 0.3, 0.25], F32), (n, 1)))
    x = dict(isnow=r.integers(-3, 1, n).astype(np.int32), snowh=u(0, 1), snice=u(0, 60, 3), sniq=u(0, 5, 3), dz=u(0.02, 1.0, 7), smc=u(0.05, 0.4, 4),
             sh2o=u(0.01, 0.2, 4))
    x["sh2o"] = np.minimum(x["sh2o"], x["smc"])

    def run(f):
        def one(P_, x_):
            df, hc, fact = f(P_, x_["isnow"], 1800.0, x_["snowh"], [x_["snice"][i] for i in range(3)], [x_["sniq"][i] for i in range(3)],
                             [x_["dz"][i] for i in range(7)], [x_["smc"][i] for i in range(4)], [x_["sh2o"][i] for i in range(4)], tksno)
            return jnp.stack(df), jnp.stack(hc), jnp.stack(fact)
        return jax.jit(jax.vmap(one))({k: jnp.asarray(v) for k, v in P.items()}, {k: jnp.asarray(v) for k, v in x.items()})
    new, old = run(nm.GroundThermalProperty), run(lt.thermoprop_before_split)
    assert all(np.isfinite(np.asarray(a)).all() for a in old)
    for a, b in zip(new, old):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert nm.thermoprop is nm.GroundThermalProperty
    for fn in ("SnowThermalProperty", "SoilThermalProperty", "GroundThermalProperty"):
        assert callable(getattr(nm, fn))


@pytest.mark.parametrize("tbot,stc_opt", [(1, 1), (2, 1), (2, 2), (1, 3)])
def test_split_soil_snow_temperature_is_bitwise_identical(tbot, stc_opt):
    import legacy_tsnosoi as lts
    n = 3000; r = np.random.default_rng(300 + 10 * tbot + stc_opt)
    u = lambda lo, hi, *sh: r.uniform(lo, hi, (n,) + sh).astype(F32)
    P = dict(ZBOT=np.full(n, 8.0, F32))
    zs = np.cumsum(r.uniform(0.03, 0.4, (n, 7)), axis=1).astype(F32)
    x = dict(isnow=r.integers(-3, 1, n).astype(np.int32), tbot=u(260, 285), zsnso=-zs, ssoil=u(-50, 50), df=u(0.05, 2.5, 7), hcpct=u(1.0e5, 3.0e6, 7),
             snowh=u(0, 1), stc=u(255, 290, 7))
    o = {"tbot": tbot, "stc": stc_opt}

    def run(f):
        def one(P_, x_):
            return jnp.stack(f(P_, o, x_["isnow"], x_["tbot"], [x_["zsnso"][i] for i in range(7)], x_["ssoil"], [x_["df"][i] for i in range(7)],
                               [x_["hcpct"][i] for i in range(7)], 1800.0, x_["snowh"], [x_["stc"][i] for i in range(7)]))
        return np.asarray(jax.jit(jax.vmap(one))({k: jnp.asarray(v) for k, v in P.items()}, {k: jnp.asarray(v) for k, v in x.items()}))
    new, old = run(nm.SoilSnowTemperatureMain), run(lts.tsnosoi_before_split)
    assert np.isfinite(old).all(), "the synthetic inputs must give finite outputs"
    assert new.tobytes() == old.tobytes()
    assert nm.tsnosoi is nm.SoilSnowTemperatureMain


def test_split_canopy_interception_and_heat_advection_is_bitwise_identical():
    import legacy_precip as lp
    n = 4000; r = np.random.default_rng(555)
    u = lambda lo, hi: r.uniform(lo, hi, n).astype(F32)
    P = dict(CH2OP=np.full(n, 0.1, F32))
    x = dict(uu=u(-10, 10), vv=u(-10, 10), elai=np.where(r.random(n) < 0.2, 0, u(0, 6)).astype(F32), esai=u(0, 1), fveg=u(0, 1), bdfall=u(50, 200),
             rain=np.where(r.random(n) < 0.5, 0, u(0, 3e-3)).astype(F32), snow=np.where(r.random(n) < 0.5, 0, u(0, 3e-3)).astype(F32), fp=u(0, 1),
             canliq=u(0, 1), canice=np.where(r.random(n) < 0.3, 0, u(0, 3)).astype(F32), tv=u(250, 295), sfctmp=u(250, 295), tg=u(250, 295))
    x["fveg"] = np.where(r.random(n) < 0.1, 0, np.where(r.random(n) < 0.1, 1, x["fveg"])).astype(F32)

    def run(f):
        def one(P_, x_):
            d = f(P_, 4.0, 1800.0, x_["uu"], x_["vv"], x_["elai"], x_["esai"], x_["fveg"], x_["bdfall"], x_["rain"], x_["snow"], x_["fp"], x_["canliq"], x_["canice"],
                  x_["tv"], x_["sfctmp"], x_["tg"])
            return jnp.stack([d[k] for k in sorted(d)])
        return np.asarray(jax.jit(jax.vmap(one))({k: jnp.asarray(v) for k, v in P.items()}, {k: jnp.asarray(v) for k, v in x.items()}))
    new, old = run(nm.precip_heat), run(lp.precip_heat_before_split)
    assert np.isfinite(old).all()
    assert new.tobytes() == old.tobytes()
    for fn in ("CanopyWaterIntercept", "PrecipitationHeatAdvect", "CanopyHydrology"):
        assert callable(getattr(nm, fn))
    assert nm.canwater is nm.CanopyHydrology
