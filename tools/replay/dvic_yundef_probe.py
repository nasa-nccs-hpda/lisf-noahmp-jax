"""Probe: does the never-initialised DepthYTmp of RunoffSurfaceDynamicVic explain the runoff mismatches?
usage: MPVER=50 python dvic_yundef_probe.py <dumpdir> [N=3000] [ntop=6]
Replays N sampled calls; for the ntop calls with the largest RUNSF difference (and 200 others), re-evaluates the port with
the undefined depth set to several values (LISJAX_DVIC_YUNDEF is read at import, so the module constant is patched)."""
import sys
import numpy as np, jax, jax.numpy as jnp
import dumpio_mp, dump50, replay_mp
dumpio_mp.load = dump50.load50
from lisf_noahmp_jax.physics import noahmp50_jax as nm
d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 6
p0, q0 = dumpio_mp.load(d); idx = np.sort(np.random.default_rng(2).choice(len(p0["DT"]), min(n, len(p0["DT"])), replace=False)); del p0, q0
pre, post = dumpio_mp.load(d, 300000, 0, idx)
o = replay_mp.options(pre); P, x = replay_mp.split_inputs(pre)
P = {k: jnp.asarray(v) for k, v in P.items()}; x = {k: jnp.asarray(v) for k, v in x.items()}
a = post["RUNSF"].astype(np.float64)
res = {}
for y in [0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
    nm._DVIC_YUNDEF = y
    r = jax.jit(jax.vmap(lambda P, x: nm.sflx_mp(P, x, o)))(P, x)
    res[y] = np.asarray(r["RUNSF"]).astype(np.float64)
e0 = np.abs(a - res[0.0]); sel = np.argsort(-e0)[:ntop]
print("calls with |diff|>1e-7 at y=0:", int((e0 > 1e-7).sum()), "of", len(a))
print("y     " + "  ".join("rec%-5d" % i for i in sel) + "   n(diff>1e-7)  max|diff| all")
for y, b in res.items():
    e = np.abs(a - b)
    print("%-6g" % y + "  ".join("%.2e" % e[i] for i in sel) + "   %5d   %.2e" % ((e > 1e-7).sum(), e.max()))
print("fortran RUNSF of those:", ["%.4e" % a[i] for i in sel], "PRCP", ["%.2e" % pre["PRCPNONC"][i] for i in sel])
