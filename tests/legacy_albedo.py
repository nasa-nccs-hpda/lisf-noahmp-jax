"""The `albedo` routine exactly as in tag v0.3.3-lis-after-handoff1, before it was split into the Fortran modules (SnowAgingBats, SnowAlbedoBats,
SnowAlbedoClass, GroundAlbedo, SurfaceAlbedo). Frozen: tests/test_fortran_modules.py compares the new code against it bit for bit."""
from lisf_noahmp_jax.physics.noahmp50_jax import *          # noqa: F401,F403  (jnp, W, MPE, TFRZ, f32, twostream)
from lisf_noahmp_jax.physics.noahmp50_jax import jnp, W, MPE, TFRZ, f32, twostream


def albedo_before_split(P, o, dt, cosz, elai, esai, tg, tv, fsno, fwet, smc1, sneqvo, sneqv, qsnow, fveg, albold, tauss):
    vai = elai + esai
    wl = elai / jnp.fmax(vai, MPE)
    ws = esai / jnp.fmax(vai, MPE)
    rho = [jnp.fmax(P["RHOL"][ib] * wl + P["RHOS"][ib] * ws, MPE) for ib in range(2)]
    tau = [jnp.fmax(P["TAUL"][ib] * wl + P["TAUS"][ib] * ws, MPE) for ib in range(2)]
    # snow age
    dela0 = 1.E-6 * dt
    arg = 5.E3 * (1. / TFRZ - 1. / tg)
    age1 = jnp.exp(arg)
    age2 = jnp.exp(jnp.fmin(0., 10. * arg))
    tage = age1 + age2 + 0.3
    dela = dela0 * tage
    dels = jnp.fmax(0.0, sneqv - sneqvo) / P["SWEMX"]
    sge = (tauss + dela) * (1.0 - dels)
    tauss_n = W(sneqv <= 0.0, 0., W(sneqv > 800., 0., jnp.fmax(0., sge)))
    fage = tauss_n / (tauss_n + 1.)
    albold_n = albold
    if o["alb"] == 1:
        sl = 2.0
        sl1 = 1. / sl
        sl2 = 2. * sl
        cf1 = ((1. + sl1) / (1. + sl2 * cosz) - sl1)
        fzen = jnp.fmax(cf1, 0.)
        albsni = [0.95 * (1. - 0.2 * fage), 0.65 * (1. - 0.5 * fage)]
        albsnd = [albsni[0] + 0.4 * fzen * (1. - albsni[0]), albsni[1] + 0.4 * fzen * (1. - albsni[1])]
    else:
        alb = P["MNSNALB"] + (albold - P["MNSNALB"]) * jnp.exp(-P["sndecayexp"] * dt / 3600.)
        alb = W(qsnow > 0., alb + jnp.fmin(qsnow, P["SWEMX"] / dt) * (P["MXSNALB"] - alb) / (P["SWEMX"] / dt), alb)
        albsni = [alb, alb]
        albsnd = [alb, alb]
        albold_n = alb
    inc = jnp.fmax(0.11 - 0.40 * smc1, 0.)
    albgrd = []
    albgri = []
    for ib in range(2):
        albsod = jnp.fmin(P["ALBSAT"][ib] + inc, P["ALBDRY"][ib])
        albsoi = albsod
        albgrd.append(albsod * (1. - fsno) + albsnd[ib] * fsno)
        albgri.append(albsoi * (1. - fsno) + albsni[ib] * fsno)
    fabd = [0, 0]; fabi = [0, 0]; ftdd = [0, 0]; ftid = [0, 0]; ftii = [0, 0]
    albd = [0, 0]; albi = [0, 0]; frevd = [0, 0]; fregd = [0, 0]; frevi = [0, 0]; fregi = [0, 0]
    bgap = f32(0.); wgap = f32(0.)
    gdir = f32(0.)
    for ib in range(2):
        fa, fr, ftd, fti, frv, frg, gdir, bg, wg = twostream(P, o, ib, 0, cosz, vai, fwet, tv, albgrd, albgri, rho, tau, fveg)
        fabd[ib], albd[ib], ftdd[ib], ftid[ib], frevd[ib], fregd[ib] = fa, fr, ftd, fti, frv, frg
        bgap, wgap = bg, wg
        fa, fr, ftd, fti, frv, frg, gdir, bg, wg = twostream(P, o, ib, 1, cosz, vai, fwet, tv, albgrd, albgri, rho, tau, fveg)
        fabi[ib], albi[ib], ftii[ib], frevi[ib], fregi[ib] = fa, fr, fti, frv, frg
        bgap, wgap = bg, wg
    ext = gdir / cosz * jnp.sqrt(1. - rho[0] - tau[0])
    fsun = (1. - jnp.exp(-ext * vai)) / jnp.fmax(ext * vai, MPE)
    fsun = W(fsun < 0.01, 0., fsun)
    zero = f32(0.)
    pos = cosz > 0.
    def Z(x):
        return W(pos, x, zero)
    return dict(albgrd=[Z(x) for x in albgrd], albgri=[Z(x) for x in albgri], albd=[Z(x) for x in albd],
                albi=[Z(x) for x in albi], fabd=[Z(x) for x in fabd], fabi=[Z(x) for x in fabi],
                ftdd=[Z(x) for x in ftdd], ftid=[Z(x) for x in ftid], ftii=[Z(x) for x in ftii],
                frevd=[Z(x) for x in frevd], frevi=[Z(x) for x in frevi], fregd=[Z(x) for x in fregd],
                fregi=[Z(x) for x in fregi], fsun=Z(fsun), bgap=Z(bgap), wgap=Z(wgap),
                tauss=W(pos, tauss_n, tauss), albold=W(pos, albold_n, albold))
