"""`tsnosoi` exactly as in tag v0.3.3-lis-after-handoff1, before the split into SoilSnowThermalDiffusion, SoilSnowTemperatureSolver and SoilSnowTemperatureMain.
Frozen: tests/test_fortran_modules.py compares the new code against it bit for bit."""
from lisf_noahmp_jax.physics.noahmp50_jax import jnp, W, f32, NL, rosr12


def tsnosoi_before_split(P, o, isnow, tbot, zsnso, ssoil, df, hcpct, dt, snowh, stc):
    zbot = P["ZBOT"] - snowh
    pf = isnow + 3
    act = [pf <= p for p in range(NL)]
    denom = [None] * NL; ddz = [None] * NL; dtsdz = [None] * NL; eflux = [None] * NL
    for k in range(NL):
        first = pf == k
        if k < NL - 1:
            den_f = -zsnso[k] * hcpct[k]
            t1_f = -zsnso[k + 1]
            den_m = (zsnso[k - 1] - zsnso[k]) * hcpct[k] if k > 0 else den_f
            t1_m = (zsnso[k - 1] - zsnso[k + 1]) if k > 0 else t1_f
            denom[k] = W(first, den_f, den_m)
            temp1 = W(first, t1_f, t1_m)
            ddz[k] = 2.0 / temp1
            dtsdz[k] = 2.0 * (stc[k] - stc[k + 1]) / temp1
        else:
            denom[k] = (zsnso[k - 1] - zsnso[k]) * hcpct[k]
            if o["tbot"] == 2:
                dtsdz[k] = (stc[k] - tbot) / (0.5 * (zsnso[k - 1] + zsnso[k]) - zbot)
                botflx = -df[k] * dtsdz[k]
            else:
                dtsdz[k] = f32(0.)
                botflx = f32(0.)
    for k in range(NL):
        first = pf == k
        if k < NL - 1:
            ef = df[k] * dtsdz[k] - ssoil
            em = (df[k] * dtsdz[k] - df[k - 1] * dtsdz[k - 1]) if k > 0 else ef
            eflux[k] = W(first, ef, em)
        else:
            eflux[k] = (-botflx - df[k - 1] * dtsdz[k - 1])
    ai = [None] * NL; bi = [None] * NL; ci = [None] * NL; rhs = [None] * NL
    for k in range(NL):
        first = pf == k
        if k < NL - 1:
            c_f = -df[k] * ddz[k] / denom[k]
            a_m = -df[k - 1] * ddz[k - 1] / denom[k] if k > 0 else f32(0.)
            c_m = -df[k] * ddz[k] / denom[k]
            ai[k] = W(first, 0.0, a_m)
            ci[k] = c_f
            b_first = -c_f + df[k] / (0.5 * zsnso[k] * zsnso[k] * hcpct[k]) if o["stc"] == 2 else -c_f
            bi[k] = W(first, b_first, -(a_m + c_m))
        else:
            ai[k] = -df[k - 1] * ddz[k - 1] / denom[k]
            ci[k] = f32(0.)
            bi[k] = -(ai[k] + ci[k])
        rhs[k] = eflux[k] / (-denom[k])
    # identity rows for inactive layers
    A = [W(act[k], ai[k] * dt, 0.) for k in range(NL)]
    B = [W(act[k], 1. + bi[k] * dt, 1.) for k in range(NL)]
    C = [W(act[k], ci[k] * dt, 0.) for k in range(NL)]
    D = [W(act[k], rhs[k] * dt, 0.) for k in range(NL)]
    sol = rosr12(A, B, C, D, pf)
    return [W(act[k], stc[k] + sol[k], stc[k]) for k in range(NL)]
