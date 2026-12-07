"""AiiStream Q4, part 2: ctypes bridge to qio.c, the native expert loader.

Built on first use with the system clang into engine/build/ (Xcode Command Line Tools);
nothing is installed. AIISTREAM_IO_THREADS sets the worker count (default 8)."""
from __future__ import annotations

import ctypes as C
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, LIBRARY = HERE / "qio.c", HERE / "build" / "libqio.dylib"
_libs = None


def _library():
    global _libs
    if _libs is None:
        if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
            LIBRARY.parent.mkdir(exist_ok=True)
            # Build beside it, then rename: a process that has the old one loaded keeps it.
            fresh = LIBRARY.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(["clang", "-O2", "-Wall", "-Wextra", "-Werror", "-dynamiclib",
                            "-o", str(fresh), str(SOURCE)], check=True)
            os.replace(fresh, LIBRARY)
        # PyDLL keeps the GIL for the short calls; CDLL releases it while waiting.
        quick, blocking = C.PyDLL(str(LIBRARY)), C.CDLL(str(LIBRARY))
        quick.qio_start.argtypes = [C.c_int]
        quick.qio_group.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        quick.qio_load.argtypes = [C.c_int, C.c_int, C.c_int]
        quick.qio_load.restype = C.c_void_p
        blocking.qio_wait.argtypes = [C.c_void_p]
        _libs = quick, blocking
    return _libs


def threads():
    return int(os.environ.get("AIISTREAM_IO_THREADS", "8"))


class Job:
    """One expert load; result() waits for it, like a concurrent.futures.Future."""

    __slots__ = ("handle", "keep")

    def __init__(self, handle, keep):
        self.handle, self.keep = handle, keep  # keep the buffers alive while reading

    def result(self):
        if self.handle is None:
            return
        handle, self.handle = self.handle, None
        error = _libs[1].qio_wait(handle)
        if error:
            raise IOError(f"native read failed: {os.strerror(error)}")


class NativeLoader:
    """Loads whole experts of one layer into the slots of one buffer set."""

    def __init__(self, buffers, metas):
        quick, _ = _library()
        if quick.qio_start(threads()):
            raise RuntimeError("could not start the native workers")
        n = len(metas)
        fd = (C.c_int * n)(*[m[0] for m in metas])
        base = (C.c_uint64 * n)(*[raw.ctypes.data for raw in buffers.raw])
        start = (C.c_int64 * n)(*[m[1] for m in metas])
        per = (C.c_int64 * n)(*buffers.per)
        self.group = quick.qio_group(n, fd, base, start, per)
        if self.group < 0:
            raise RuntimeError("too many expert groups")
        self.buffers = buffers
        self.slots, self.experts = buffers.shapes[0][0], metas[0][4][0]
        self.bytes_per_expert = sum(buffers.per)
        self._load = quick.qio_load

    def load(self, slot, expert):
        if not (0 <= slot < self.slots and 0 <= expert < self.experts):
            raise IndexError(f"slot {slot} / expert {expert} out of range")
        handle = self._load(self.group, slot, expert)
        if not handle:
            raise MemoryError("native load not queued")
        return Job(handle, self.buffers.buffers)
