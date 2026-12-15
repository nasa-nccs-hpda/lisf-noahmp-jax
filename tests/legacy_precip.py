"""`precip_heat` exactly as in tag v0.3.3-lis-after-handoff1, before the split into CanopyWaterIntercept and PrecipitationHeatAdvect.
Frozen: tests/test_fortran_modules.py compares the new code against it bit for bit."""
from lisf_noahmp_jax.physics.noahmp50_jax import jnp, W, CWAT, CICE


def precip_heat_before_split(P, vegtyp, dt, uu, vv, elai, esai, fveg, bdfall, rain, snow, fp, canliq, canice, tv, sfctmp, tg):
    maxliq = fveg * P["CH2OP"] * (elai + esai)         # 4.1/5.0: canopy capacities are scaled by the vegetation fraction
    vai = elai + esai
    has = vai > 0.
    qintr = fveg * rain * fp
    qintr = jnp.fmin(qintr, (maxliq - canliq) / dt * (1. - jnp.exp(-rain * dt / jnp.fmax(maxliq, 1e-30))))
    qintr = jnp.fmax(qintr, 0.)
    qdripr = fveg * rain - qintr
    qthror = (1. - fveg) * rain
    canliq_a = jnp.fmax(0., canliq + qintr * dt)
    # no canopy: buried
    qdripr_b = W(canliq > 0., canliq / dt, 0.)
    canliq_b = W(canliq > 0., 0.0, canliq)
    qintr = W(has, qintr, 0.)
    qdripr = W(has, qdripr, qdripr_b)
    qthror = W(has, qthror, rain)
    canliq = W(has, canliq_a, canliq_b)
    pah_ac = fveg * rain * (CWAT / 1000.0) * (sfctmp - tv)
    pah_cg = qdripr * (CWAT / 1000.0) * (tv - tg)
    pah_ag = qthror * (CWAT / 1000.0) * (sfctmp - tg)
    maxsno = fveg * 6.6 * (0.27 + 46. / bdfall) * (elai + esai)
    qints = fveg * snow * fp
    qints = jnp.fmin(qints, (maxsno - canice) / dt * (1. - jnp.exp(-snow * dt / jnp.fmax(maxsno, 1e-30))))
    qints = jnp.fmax(qints, 0.)
    ft = jnp.fmax(0.0, (tv - 270.15) / 1.87E5)
    fv = jnp.sqrt(uu * uu + vv * vv) / 1.56E5
    icedrip = jnp.fmax(0., canice) * (fv + ft)
    icedrip = jnp.fmin(canice / dt + qints, icedrip)   # 4.x: constraint to keep the water balance
    qdrips = (fveg * snow - qints) + icedrip
    qthros = (1.0 - fveg) * snow
    canice_a = jnp.fmax(0., canice + (qints - icedrip) * dt)
    qdrips_b = W(canice > 0., canice / dt, 0.)
    canice_b = W(canice > 0., 0.0, canice)
    qints = W(has, qints, 0.)
    qdrips = W(has, qdrips, qdrips_b)
    qthros = W(has, qthros, snow)
    canice = W(has, canice_a, canice_b)
    fwet = W(canice > 0., jnp.fmax(0., canice) / jnp.fmax(maxsno, 1.e-06),
             jnp.fmax(0., canliq) / jnp.fmax(maxliq, 1.e-06))
    fwet = jnp.power(jnp.fmin(fwet, 1.), 0.667)
    cmc = canliq + canice
    pah_ac = pah_ac + fveg * snow * (CICE / 1000.0) * (sfctmp - tv)
    pah_cg = pah_cg + qdrips * (CICE / 1000.0) * (tv - tg)
    pah_ag = pah_ag + qthros * (CICE / 1000.0) * (sfctmp - tg)
    pahv = pah_ac - pah_cg
    pahg = pah_cg
    pahb = pah_ag
    mid = (fveg > 0.0) & (fveg < 1.0)
    lo = fveg <= 0.0
    pahg2 = W(mid, pahg / jnp.fmax(fveg, 1e-30), W(lo, 0.0, pahg))
    pahb2 = W(mid, pahb / jnp.fmax(1.0 - fveg, 1e-30), W(lo, pahg + pahb, W(fveg >= 1.0, 0.0, pahb)))
    pahv2 = W(lo, 0.0, pahv)
    pahv = jnp.fmin(jnp.fmax(pahv2, -20.0), 20.0)
    pahg = jnp.fmin(jnp.fmax(pahg2, -20.0), 20.0)
    pahb = jnp.fmin(jnp.fmax(pahb2, -20.0), 20.0)
    qrain = qdripr + qthror
    qsnow = qdrips + qthros
    snowhin = qsnow / bdfall
    return dict(canliq=canliq, canice=canice, fwet=fwet, cmc=cmc, pahv=pahv, pahg=pahg, pahb=pahb, qrain=qrain,
                qsnow=qsnow, snowhin=snowhin)
