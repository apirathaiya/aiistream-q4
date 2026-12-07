"""AiiStream Q4, part 3: the engine on top of the streaming model.

Decode (one token):
  - each layer keeps a pool of recently used experts in GPU-visible memory (least recently
    used leaves first); a routed expert already there costs no read;
  - missing experts are read by native worker threads straight into their pool slots;
  - each layer's expert computation is queued on the GPU without waiting, so the GPU works
    while Python prepares the next layer.
Prefill (long prompts): when a chunk routes so many rows that MLX uses its block kernel,
every expert of the layer is needed; the whole stack is then read in large pieces straight
into one of two buffers, the next layer's while this one computes.

The model's router makes every decision. The engine changes only where expert bytes live
and when they are read; the same MLX kernels run on the same bytes.

Usage:
    model, reader = build_streaming_model(checkpoint)
    engine = Engine(model, reader, slots=32)
    engine.use("aiistream")   # or "direct": plain on-demand streaming
"""
from __future__ import annotations

from collections import OrderedDict

import mlx.core as mx
import numpy as np
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort

import aiistream_q4_model as streaming
import aiistream_q4_native as native

TENSORS = [f"{p}.{k}" for p in ("gate_proj", "up_proj", "down_proj")
           for k in ("weight", "scales", "biases")]
PIECE = 8 << 20  # bytes per read task of a whole-stack prefill read


def _prefix(layer):
    return f"model.layers.{layer}.mlp.switch_mlp."


class Buffers:
    """`slots` experts of all nine tensors in MLX memory, written through numpy views."""

    def __init__(self, reader, prefix, slots):
        self.buffers, self.raw, self.shapes, self.dtypes, self.per = [], [], [], [], []
        for name in TENSORS:
            _, _, nbytes, dtype, shape = reader.meta[prefix + name]
            per = nbytes // shape[0]
            buf = mx.zeros((slots * per,), dtype=mx.uint8)
            mx.eval(buf)
            raw = np.asarray(buf)
            if not raw.flags.writeable or raw.ctypes.data != np.asarray(buf).ctypes.data:
                raise RuntimeError("numpy does not share the MLX buffer")
            self.buffers.append(buf)
            self.raw.append(raw)
            self.shapes.append((slots,) + shape[1:])
            self.dtypes.append(mx.bfloat16 if dtype == "BF16" else mx.uint32)
            self.per.append(per)
        self.loading = {}  # slot -> jobs

    def finish(self, slots=None):
        for slot in list(self.loading) if slots is None else slots:
            for job in self.loading.pop(slot, []):
                job.result()

    def arrays(self):
        return [b.view(d).reshape(s) for b, d, s in zip(self.buffers, self.dtypes, self.shapes)]


class Pool:
    """One layer's experts in `slots` slots, least recently used first out."""

    def __init__(self, reader, layer, slots, use_native):
        self.reader, self.prefix = reader, _prefix(layer)
        self.buffers = Buffers(reader, self.prefix, slots)
        self.metas = [reader.meta[self.prefix + name] for name in TENSORS]
        self.loader = native.NativeLoader(self.buffers, self.metas) if use_native else None
        self.empty()

    def empty(self):
        self.buffers.finish()
        self.where = OrderedDict()  # expert -> slot, oldest first
        self.free = list(range(self.buffers.shapes[0][0]))

    def _load(self, slot, expert):
        if self.loader is not None:
            self.buffers.loading[slot] = [self.loader.load(slot, expert)]
            self.reader.bytes += self.loader.bytes_per_expert
            return
        jobs = []
        for (fd, start, _, _, _), raw, per in zip(self.metas, self.buffers.raw,
                                                  self.buffers.per):
            jobs.append(self.reader.pool.submit(
                self.reader._fill, fd, memoryview(raw[slot * per:(slot + 1) * per]),
                start + expert * per))
            self.reader.bytes += per
        self.buffers.loading[slot] = jobs

    def place(self, expert, keep):
        """Return (slot, was already there). `keep` experts are never evicted."""
        slot = self.where.get(expert)
        if slot is not None:
            self.where.move_to_end(expert)
            return slot, True
        if self.free:
            slot = self.free.pop()
        else:
            victim = next(e for e in self.where if e not in keep)
            slot = self.where.pop(victim)
            self.buffers.finish([slot])
        self._load(slot, expert)
        self.where[expert] = slot
        return slot, False


class Stacks:
    """Two whole-stack buffer sets for long prefill, created on first use.

    Layer L+1 uses the set of layer L-1. Layer L's router evaluation needs layer L-1's
    output, so after it layer L-1's expert computation is done and its set may be
    overwritten."""

    def __init__(self, reader, experts):
        self.reader, self.experts = reader, experts
        self.sets = None
        self.holds = [None, None]

    def _set(self, layer):
        if self.sets is None:
            self.sets = [Buffers(self.reader, _prefix(0), self.experts) for _ in range(2)]
        return self.sets[layer % 2]

    def start(self, layer):
        buffers = self._set(layer)
        if self.holds[layer % 2] == layer:
            return
        buffers.finish()
        jobs = []
        for name, raw in zip(TENSORS, buffers.raw):
            fd, start, nbytes, _, shape = self.reader.meta[_prefix(layer) + name]
            if nbytes != raw.nbytes or shape[0] != self.experts:
                raise ValueError(f"layer {layer} {name}: unexpected size")
            view = memoryview(raw)
            for at in range(0, nbytes, PIECE):
                jobs.append(self.reader.pool.submit(
                    self.reader._fill, fd, view[at:min(at + PIECE, nbytes)], start + at))
            self.reader.bytes += nbytes
        buffers.loading = {0: jobs}
        self.holds[layer % 2] = layer

    def arrays(self, layer):
        buffers = self._set(layer)
        if self.holds[layer % 2] != layer:
            raise RuntimeError(f"layer {layer} stack was not started")
        self.reader.wait(buffers.loading.pop(0, []))
        return buffers.arrays()

    def forget(self):
        for buffers in self.sets or []:
            buffers.finish()
        self.holds = [None, None]


class _State:
    def __init__(self, layers, stacks, pools):
        self.layers, self.stacks, self.pools = layers, stacks, pools
        self.hits = self.misses = 0


class AiiStreamSwitch(streaming.StreamingSwitchGLU):
    def __init__(self, base, layer, state):
        super().__init__(base._prefix, base._reader, base._activation, base._quant)
        self._layer = layer
        self._state = state  # not an mlx parameter: _State is a plain object

    def _project(self, h, t, idx, sorted_indices):
        return mx.gather_qmm(h, t[0], t[1], t[2], rhs_indices=idx, transpose=True,
                             sorted_indices=sorted_indices, **self._quant)

    def _whole_stack(self, x, indices):
        """The block-kernel branch of StreamingSwitchGLU over a whole-stack buffer, or None
        when the chunk does not take the block kernel."""
        streaming.mx_eval(indices)
        state, layer = self._state, self._layer
        if not (indices.size >= 64 and indices.size // state.stacks.experts >= 4):
            return None
        state.stacks.start(layer)
        if layer + 1 < state.layers:
            state.stacks.start(layer + 1)
        a = state.stacks.arrays(layer)
        gate, up, down = a[0:3], a[3:6], a[6:9]
        x = mx.expand_dims(x, (-2, -3))
        shape = indices.shape
        x, idx, inv_order = _gather_sort(x, indices)
        x_up = self._project(x, up, idx, True)
        x_gate = self._project(x, gate, idx, True)
        x = self._project(self._activation(x_up, x_gate), down, idx, True)
        return _scatter_unsort(x, inv_order, shape).squeeze(-2)

    def __call__(self, x, indices):
        state = self._state
        if x.shape[:2] != (1, 1):
            out = self._whole_stack(x, indices)
            return out if out is not None else super().__call__(x, indices)
        streaming.mx_eval(indices)
        wanted = np.array(indices).reshape(-1).tolist()
        pool = state.pools[self._layer]
        keep, slots = set(wanted), []
        for expert in wanted:
            slot, there = pool.place(expert, keep)
            slots.append(slot)
            state.hits += there
            state.misses += not there
        pool.reader.wait([j for s in slots for j in pool.buffers.loading.pop(s, [])])
        a = pool.buffers.arrays()
        gate, up, down = a[0:3], a[3:6], a[6:9]
        idx = mx.array(np.array(slots, dtype=np.uint32).reshape(indices.shape))
        x = mx.expand_dims(x, (-2, -3))
        x_up = self._project(x, up, idx, False)
        x_gate = self._project(x, gate, idx, False)
        out = self._project(self._activation(x_up, x_gate), down, idx, False).squeeze(-2)
        # Queue the GPU work now. This layer's slots are written again only in the next
        # token, whose input depends on `out`.
        mx.async_eval(out)
        return out


class Engine:
    """Switches a streaming model between "direct" and "aiistream". The pool memory
    (slots x 40 layers x ~1.77 MB) is allocated here, whichever mode is used."""

    MODES = ("direct", "aiistream")

    def __init__(self, model, reader, slots=32, use_native=True):
        self.layers = list(model.layers)
        top_k = model.layers[0].mlp.top_k
        if slots < top_k:
            raise ValueError(f"a pool needs at least {top_k} slots")
        experts = reader.meta[_prefix(0) + "gate_proj.weight"][4][0]
        pools = [Pool(reader, i, slots, use_native) for i in range(len(self.layers))]
        self.state = _State(len(self.layers), Stacks(reader, experts), pools)
        self.direct = [layer.mlp.switch_mlp for layer in self.layers]
        self.fast = [AiiStreamSwitch(b, i, self.state) for i, b in enumerate(self.direct)]
        self.mode = None

    def use(self, mode):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.empty()
        for layer, direct, fast in zip(self.layers, self.direct, self.fast):
            layer.mlp.switch_mlp = direct if mode == "direct" else fast
        self.mode = mode

    def empty(self):
        """Forget pool and stack contents (bytes stay valid; nothing is assumed held)."""
        self.state.stacks.forget()
        for pool in self.state.pools:
            pool.empty()

    def close(self):
        self.empty()
