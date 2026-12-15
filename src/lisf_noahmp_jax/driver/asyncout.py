"""Background history writer: netCDF output of one interval runs in a spawned worker process while the main process prepares and
runs the next interval. netCDF-C is not thread-safe, so a process (not a thread) is used. Several workers (LISJAX_WRITE_PROCS, default min(4, cpus/4)) write different files at once; each file is complete and independent.
LISJAX_FORCING_PROCS=1 (the same switch as the parallel forcing reader; set it in scripts without a __main__ guard) writes
synchronously instead."""
import os
import queue
import threading
import time

import numpy as np


class AsyncWriter:
    def __init__(self):
        self.futs = []
        self.ex = None
        n = int(os.environ.get("LISJAX_FORCING_PROCS", min(8, len(os.sched_getaffinity(0)))))
        self._slots = None; self.nw = 1; self.t_slotwait = 0.0
        self._lock = threading.Lock()                          # submit_fields is called from several threads
        if n > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            nw = int(os.environ.get("LISJAX_WRITE_PROCS", max(1, min(4, n // 4))))     # files are independent; each is written by one process
            self.ex = ProcessPoolExecutor(nw, mp_context=mp.get_context("spawn"))
            self.nw = nw

    def submit_fields(self, fn, path, grid, label, fields):
        """submit(fn, path, grid, label, fields) with the field arrays handed over in shared memory: only a small message is pickled, the writer process
        reads the arrays in place (pickling 20 MB per file through one feeder thread was the limit of the writers). Falls back to pickling if a file
        does not fit its slot."""
        if self.ex is None:
            return fn(path, grid, label, fields)
        flat, meta, total = [], [], 0
        for name, arr, layered, units, base in fields:
            parts = []
            for a in (arr if layered else [arr]):
                a = np.ascontiguousarray(a, np.float32)
                parts.append((total, a.size)); flat.append(a); total += a.size * 4
            meta.append((name, parts, layered, units, base))
        with self._lock:
            if self._slots is None:
                from multiprocessing import shared_memory
                size = int(total * 1.25) + 4096
                n = 2 * self.nw + 2
                slots = [shared_memory.SharedMemory(create=True, size=size) for _ in range(n)]
                self._free = queue.Queue()
                for i in range(n):
                    self._free.put(i)
                self._slots = slots
        if total > self._slots[0].size:
            return self.submit(fn, path, grid, label, fields)
        t_w = time.time()
        i = self._free.get()                                  # blocks while every slot is being written: the writers set the pace
        self.t_slotwait += time.time() - t_w
        buf = self._slots[i].buf
        o = 0
        for a in flat:
            buf[o:o + a.size * 4] = a.view(np.uint8).reshape(-1) if a.size else b""
            o += a.size * 4
        fut = self.ex.submit(_write_shm, fn, path, grid, label, meta, self._slots[i].name)
        fut.add_done_callback(lambda _f, i=i: self._free.put(i))
        with self._lock:
            self.futs.append(fut)
            self.futs = [f for f in self.futs if not f.done() or f.result() is not None]

    def submit(self, fn, *args):
        """fn must be a module-level function and args picklable."""
        if self.ex is None:
            fn(*args)
        else:
            self.futs.append(self.ex.submit(fn, *args))
            self.futs = [f for f in self.futs if not f.done() or f.result() is not None]    # drop finished ones, re-raise errors early

    def close(self):
        """Wait for all pending writes (re-raising any error), then stop the worker."""
        for f in self.futs:
            f.result()
        self.futs = []
        if self.ex is not None:
            self.ex.shutdown()
            self.ex = None
        for sh in (self._slots or []):
            sh.close(); sh.unlink()
        self._slots = None


_ATT = {}


def _write_shm(fn, path, grid, label, meta, shm_name):
    """Worker side of submit_fields: views of the shared slot as the field arrays, then fn(path, grid, label, fields)."""
    sh = _ATT.get(shm_name)
    if sh is None:
        from multiprocessing import shared_memory
        sh = shared_memory.SharedMemory(name=shm_name)            # the creating process owns and unlinks it
        _ATT[shm_name] = sh
    fields = []
    for name, parts, layered, units, base in meta:
        arrs = [np.ndarray((n,), np.float32, buffer=sh.buf, offset=o) for o, n in parts]
        fields.append((name, arrs if layered else arrs[0], layered, units, base))
    fn(path, grid, label, fields)
