"""Run Fortran-recorded Noah-MP 5.0 calls through the JAX physics and save every output array, to compare two versions of the code bit for bit.

usage: python tools/replay/save_replay_outputs.py <dumpdir> <out.npz> [max_records] [start] [sample:N]     (same selection arguments as replay_mp.py)
       python tools/replay/save_replay_outputs.py --compare a.npz b.npz        -> exits 1 if any output differs in its raw bytes

Used as the gate of the module split (R's request: routines named like the Fortran modules): the split must not change a single bit."""
import sys
import numpy as np


def compare(a, b):
    A, B = np.load(a), np.load(b)
    bad = [k for k in A.files if k not in B.files or A[k].shape != B[k].shape or A[k].tobytes() != B[k].tobytes()]
    extra = sorted(set(B.files) - set(A.files))
    print(f"{len(A.files)} arrays in {a}; {len(B.files)} in {b}; differing: {len(bad)} {bad[:8]}; only in the second: {extra[:8]}")
    return 0 if not bad and not extra else 1


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    import jax, jax.numpy as jnp
    import dumpio_mp, dump50, replay_mp
    from lisf_noahmp_jax.physics import noahmp50_jax as nm
    dumpio_mp.load = dump50.load50
    ddir, outp = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    maxr = int(rest[0]) if len(rest) > 0 else None
    start = int(rest[1]) if len(rest) > 1 else 0
    idx = None
    if len(rest) > 2 and rest[2].startswith("sample"):
        n = int(rest[2].split(":")[1]); rng = np.random.default_rng(1)
        p0, _ = dumpio_mp.load(ddir)
        sn = np.where((p0["SWE"] > 0) | (p0["ISNOW"] < 0))[0]
        idx = np.unique(np.concatenate([rng.choice(len(p0["DT"]), n, replace=False), sn])); del p0
    pre, post = dumpio_mp.load(ddir, maxr, start, idx)
    o = replay_mp.options(pre); P, x = replay_mp.split_inputs(pre)
    fn = jax.jit(jax.vmap(lambda P, x: nm.sflx_mp(P, x, o)))
    N = len(x["DT"]); outs = []
    for i in range(0, N, 20000):
        sl = slice(i, i + 20000)
        r = fn({k: jnp.asarray(v[sl]) for k, v in P.items()}, {k: jnp.asarray(v[sl]) for k, v in x.items()})
        outs.append({k: np.stack([np.asarray(e) for e in v], -1) if isinstance(v, list) else np.asarray(v) for k, v in r.items()})
    d = {k: np.concatenate([q[k] for q in outs], axis=0) for k in outs[0]}
    np.savez(outp, **d)
    print(f"saved {len(d)} output arrays for {N} calls to {outp}")
