"""AiiStream Q4, part 1: the streaming model.

Routed experts and n-gram table rows are read from the checkpoint on the SSD per call;
everything else stays in memory. Each streamed module computes with the same MLX operations
as the stock mlx-lm module it replaces, so output is byte-identical to stock mlx-lm.

Rule: nothing here draws MLX random numbers during a forward, so seeded sampling follows
the same random sequence as stock mlx-lm."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
from mlx_lm.models import qwen4_exp


mx_eval = mx.eval  # a benchmark may wrap this to time GPU waits
STREAMED = (".mlp.switch_mlp.", ".ple_embedding.ngram_embedding.")
DTYPES = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16}


class RowReader:
    """pread selected rows (first axis) of tensors in safetensors shards."""

    def __init__(self, checkpoint: Path, workers: int = 8):
        self.checkpoint = Path(checkpoint)
        self.fds, self.meta, self.shard_of = [], {}, {}
        for path in sorted(self.checkpoint.glob("*.safetensors")):
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            fd = os.open(path, os.O_RDONLY)
            self.fds.append(fd)
            for key, m in header.items():
                self.meta[key] = (fd, 8 + n + m["data_offsets"][0],
                                  m["data_offsets"][1] - m["data_offsets"][0],
                                  m["dtype"], tuple(m["shape"]))
                self.shard_of[key] = path
        self.pool = ThreadPoolExecutor(workers)
        self.bytes = 0

    def close(self):
        self.pool.shutdown()
        for fd in self.fds:
            os.close(fd)

    @staticmethod
    def _fill(fd, view, offset):
        got = 0
        while got < len(view):
            n = os.preadv(fd, [view[got:]], offset + got)
            if n <= 0:
                raise IOError(f"short read at {offset + got}")
            got += n

    @staticmethod
    def wait(jobs):
        for job in jobs:
            job.result()

    def read(self, requests):
        """requests: [(key, [row ids])] -> [mx.array of shape (len(ids), *row_shape)]."""
        buffers, jobs = [], []
        for key, ids in requests:
            fd, start, nbytes, dtype, shape = self.meta[key]
            per = nbytes // shape[0]
            buf = np.empty((len(ids), per), dtype=np.uint8)
            for i, row in enumerate(ids):
                if not 0 <= row < shape[0]:
                    raise IndexError(f"row {row} outside {key} {shape}")
                jobs.append(self.pool.submit(
                    self._fill, fd, memoryview(buf[i]), start + row * per))
            buffers.append((buf, dtype, (len(ids),) + shape[1:]))
            self.bytes += per * len(ids)
        self.wait(jobs)
        arrays = []
        for buf, dtype, shape in buffers:
            arr = mx.array(buf.view(DTYPES[dtype]).reshape(shape))
            arrays.append(arr.view(mx.bfloat16) if dtype == "BF16" else arr)
        return arrays


class StreamingSwitchGLU(nn.Module):
    """Stock SwitchGLU.__call__ over only the routed experts, ids remapped to 0..k-1."""

    def __init__(self, prefix, reader, activation, quant):
        super().__init__()
        self._prefix = prefix
        self._reader = reader
        self._activation = activation
        self._quant = quant

    def __call__(self, x, indices):
        mx_eval(indices)
        src = np.array(indices)
        stack = self._reader.meta[self._prefix + "gate_proj.weight"][4][0]
        do_sort = src.size >= 64
        # MLX GatherQMM::eval_gpu switches to a block kernel (different rounding) when
        # sorted and rows >= 16 and rows // experts_in_stack >= 4. The decision must be the
        # one the FULL stack gets, otherwise logits differ from stock.
        block_kernel = do_sort and src.size // stack >= 4
        if block_kernel:
            # Long prefill: nearly every expert is routed anyway, so pass the same stack.
            ids, idx = np.arange(stack), indices
        else:
            ids, remapped = np.unique(src, return_inverse=True)
            idx = mx.array(remapped.reshape(src.shape).astype(np.uint32))
        keys = [f"{self._prefix}{proj}.{kind}"
                for proj in ("gate_proj", "up_proj", "down_proj")
                for kind in ("weight", "scales", "biases")]
        a = self._reader.read([(k, ids.tolist()) for k in keys])
        gate, up, down = a[0:3], a[3:6], a[6:9]

        def project(h, t):
            return mx.gather_qmm(
                h, t[0], t[1], t[2], rhs_indices=idx, transpose=True,
                sorted_indices=block_kernel, **self._quant)

        x = mx.expand_dims(x, (-2, -3))
        shape = idx.shape
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, idx)
        x_up = project(x, up)
        x_gate = project(x, gate)
        x = project(self._activation(x_up, x_gate), down)
        if do_sort:
            x = _scatter_unsort(x, inv_order, shape)
        return x.squeeze(-2)


class StreamingTable(nn.Module):
    """Stock QuantizedEmbedding.__call__ over only the looked-up rows."""

    def __init__(self, prefix, reader, quant):
        super().__init__()
        self._prefix = prefix
        self._reader = reader
        self._quant = quant

    def __call__(self, x):
        mx_eval(x)
        src = np.array(x)
        ids, remapped = np.unique(src, return_inverse=True)
        idx = mx.array(remapped.reshape(src.shape).astype(np.uint32))
        weight, scales, biases = self._reader.read(
            [(f"{self._prefix}{kind}", ids.tolist())
             for kind in ("weight", "scales", "biases")])
        return mx.dequantize(
            weight[idx], scales=scales[idx], biases=biases[idx], **self._quant)


def build_streaming_model(checkpoint):
    """Return (model, reader)."""
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    quant = config["quantization"]
    q = {"group_size": quant["group_size"], "bits": quant["bits"],
         "mode": quant.get("mode", "affine")}
    reader = RowReader(checkpoint)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))

    # Replace the streamed modules before anything is evaluated.
    for i, layer in enumerate(model.layers):
        prefix = f"model.layers.{i}."
        layer.mlp.switch_mlp = StreamingSwitchGLU(
            prefix + "mlp.switch_mlp.", reader, layer.mlp.switch_mlp.activation, q)
        if layer.ple is not None:
            tables = layer.ple.ple_embedding.ngram_embedding
            layer.ple.ple_embedding.ngram_embedding = [
                StreamingTable(
                    f"{prefix}ple.ple_embedding.ngram_embedding.{h}.", reader, q)
                for h in range(len(tables))]

    def quantized_here(path, module):
        if isinstance(quant.get(path), dict):
            return quant[path]
        return hasattr(module, "to_quantized") and f"{path}.scales" in reader.meta

    nn.quantize(model, class_predicate=quantized_here, **q)

    weights = {}
    for shard in sorted(set(reader.shard_of.values())):
        weights.update({k: v for k, v in mx.load(str(shard)).items()
                        if not any(s in k for s in STREAMED)})
    weights = model.sanitize(weights)
    wanted = {k for k, _ in tree_flatten(model.parameters())}
    # A parameter left at its random init would silently give wrong output.
    if wanted != set(weights):
        raise ValueError(
            f"resident weights differ: missing {sorted(wanted - set(weights))[:5]}, "
            f"unexpected {sorted(set(weights) - wanted)[:5]}")
    model.load_weights(list(weights.items()))
    model.eval()
    mx.eval(model.parameters())
    return model, reader
