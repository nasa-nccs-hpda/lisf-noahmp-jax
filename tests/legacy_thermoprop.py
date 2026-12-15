"""`thermoprop` exactly as in tag v0.3.3-lis-after-handoff1, before the split into SnowThermalProperty, SoilThermalProperty and GroundThermalProperty.
Frozen: tests/test_fortran_modules.py compares the new code against it bit for bit."""
from lisf_noahmp_jax.physics.noahmp50_jax import jnp, W, NL, NSOIL, DENICE, DENH2O, CICE, CWAT, CPAIR, tdfcnd


def thermoprop_before_split(P, isnow, dt, snowh, snice, sniq, dz, smc, sh2o, tksno=1):
    """returns df[7], hcpct[7], fact[7]; snice/sniq length 3 (snow layers), dz length 7"""
    df = [None] * NL
    hc = [None] * NL
    fact = [None] * NL
    for p in range(3):
        a = isnow + 3 <= p
        dzs = W(a, dz[p], 1.0)
        snicev = jnp.fmin(1., snice[p] / (dzs * DENICE))
        epore = 1. - snicev
        snliqv = jnp.fmin(epore, sniq[p] / (dzs * DENH2O))
        bdsnoi = (snice[p] + sniq[p]) / dzs
        hc[p] = W(a, CICE * snicev + CWAT * snliqv, 0.)
        if tksno == 1:
            k_ = 3.2217E-6 * bdsnoi ** 2.                            # Stieglitz (Yen 1965)
        elif tksno == 2:
            k_ = 2e-2 + 2.5e-6 * bdsnoi * bdsnoi                     # Anderson 1976
        elif tksno == 3:
            k_ = 0.35 + 0. * bdsnoi                                  # constant
        elif tksno == 4:
            k_ = 2.576e-6 * bdsnoi ** 2. + 0.074                     # Verseghy 1991
        else:
            k_ = 2.22 * (bdsnoi / 1000.0) ** 1.88                    # Douville (Yen 1981)
        df[p] = W(a, k_, 0.)
    for k in range(NSOIL):
        p = k + 3
        sice = smc[k] - sh2o[k]
        hc[p] = sh2o[k] * CWAT + (1.0 - P["SMCMAX"][k]) * P["CSOIL"] + (P["SMCMAX"][k] - smc[k]) * CPAIR + sice * CICE
        d = tdfcnd(P, k, smc[k], sh2o[k])
        df[p] = W(P["URBAN_FLAG"] > 0.5, 3.24, d)
    for p in range(NL):
        a = isnow + 3 <= p
        fact[p] = W(a, dt / (hc[p] * W(a, dz[p], 1.0)), 0.)
    # top-layer conductivity adjustment
    df3_0 = (df[3] * dz[3] + 0.35 * snowh) / (snowh + dz[3])
    dfl0 = df[2]
    dzl0 = dz[2]
    df3_1 = (df[3] * dz[3] + dfl0 * dzl0) / (dzl0 + dz[3])
    df[3] = W(isnow == 0, df3_0, df3_1)
    return df, hc, fact
