"""Optional cache of the compiled one-chunk program (LISJAX_EXEC_CACHE=<directory>).

The first call of the jitted chunk costs a Python trace (about 20 s on the developer's case, even when the XLA compilation cache hits) plus the
compile (about 2 min the first time). With this cache the compiled executable of the first run is serialized (jax.experimental.serialize_executable)
and later runs load it and skip both. The key covers the JAX and jaxlib versions, the device kind, the source of the package, the option set and the
shapes and dtypes of every argument, so a changed code, option, grid or GPU makes a new entry. Any failure (no entry, unreadable entry, a version
the serializer does not support) falls back silently to the normal jit, so results never depend on the cache: the same executable runs."""
import hashlib
import os
import pickle
import sys
import time

import jax


def _src_digest():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if f.endswith(".py"):
                h.update(os.path.join(d, f)[len(root):].encode())
                with open(os.path.join(d, f), "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()


def _key(args, extra):
    leaves, treedef = jax.tree_util.tree_flatten(args)
    h = hashlib.sha256()
    h.update(repr((jax.__version__, getattr(jax.lib, "__version__", ""), jax.devices()[0].device_kind, str(treedef), extra)).encode())
    h.update(_src_digest().encode())
    for a in leaves:
        h.update(repr((tuple(a.shape), str(a.dtype))).encode())
    return h.hexdigest()[:40]


class ChunkExecutable:
    """Callable with the signature of the jitted chunk. Uses the cached executable for the shapes it was built for, the jit otherwise."""

    def __init__(self, jitted, cache_dir, extra=""):
        self.jit, self.dir, self.extra = jitted, cache_dir, extra
        self.exe = None
        self.shapes = None
        self.how = "jit"          # "loaded", "saved" or "jit"

    def _shapes(self, args):
        return [(tuple(a.shape), str(a.dtype)) for a in jax.tree_util.tree_leaves(args)]

    def __call__(self, *args):
        if self.dir and self.exe is None and self.shapes is None:
            self.shapes = self._shapes(args)
            t = time.time()
            try:
                key = _key(args, self.extra)
                path = os.path.join(self.dir, f"chunk_{key}.pkl")
                if os.path.exists(path):
                    from jax.experimental.serialize_executable import deserialize_and_load
                    with open(path, "rb") as fh:
                        payload, in_tree, out_tree = pickle.load(fh)
                    self.exe = deserialize_and_load(payload, in_tree, out_tree)
                    self.how = "loaded"
                else:
                    from jax.experimental.serialize_executable import serialize
                    self.exe = self.jit.lower(*args).compile()
                    os.makedirs(self.dir, exist_ok=True)
                    tmp = path + f".tmp{os.getpid()}"
                    with open(tmp, "wb") as fh:
                        pickle.dump(serialize(self.exe), fh)
                    os.replace(tmp, path)
                    self.how = "saved"
                print(f"[exec cache] {self.how} chunk executable ({time.time() - t:.1f} s)", flush=True)
            except Exception as e:                                           # never let the cache change a run
                print(f"[exec cache] not used ({type(e).__name__}: {str(e)[:120]})", file=sys.stderr, flush=True)
                self.exe, self.how = None, "jit"
        if self.exe is not None and self._shapes(args) == self.shapes:
            return self.exe(*args)
        return self.jit(*args)
