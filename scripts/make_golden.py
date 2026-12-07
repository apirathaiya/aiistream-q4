#!/usr/bin/env python3
"""Produce the independent reference: stock mlx-lm model code on the unmodified checkpoint.

The full model does not fit in 16 GB, so the two huge groups (a layer's 256 experts, one
n-gram table) are loaded with MLX's own safetensors loader just before the stock module
runs and released right after; everything else is loaded once. The stock modules compute
unchanged. This script never imports the engine. Slow (minutes per case); run it once.

    python scripts/make_golden.py                       # -> bench-results/golden.json
    python scripts/verify_identity.py --golden bench-results/golden.json
"""
from __future__ import annotations

import argparse
import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.models import qwen4_exp

import _common as common


def _is_big(key):
    return ".mlp.switch_mlp." in key or ".ple_embedding.ngram_embedding." in key


class _OnDemand:
    """Mixin: load this stock module's own tensors, call the stock __call__, release."""

    def __call__(self, *args):
        stub = dict(tree_flatten(self.parameters()))
        loaded = {}
        for shard in self._shards:
            data = mx.load(shard)
            loaded.update({name: data[self._prefix + name]
                           for name in stub if self._prefix + name in data})
        if set(loaded) != set(stub):
            raise ValueError(f"{self._prefix}: tensors missing {sorted(set(stub) - set(loaded))}")
        self.load_weights(list(loaded.items()))
        out = self._stock_call(*args)
        mx.eval(out)
        self.load_weights(list(stub.items()))
        del loaded
        mx.clear_cache()
        return out


def _make_on_demand(module, prefix, shards):
    base = type(module)
    module.__class__ = type("OnDemand" + base.__name__, (_OnDemand, base), {})
    module._stock_call = base.__call__.__get__(module)
    module._prefix = prefix
    module._shards = shards


def build_reference_model(checkpoint):
    config = json.loads((checkpoint / "config.json").read_text())
    quant = config["quantization"]
    shards = [str(p) for p in sorted(checkpoint.glob("*.safetensors"))]
    everything = {}
    for shard in shards:
        everything.update(mx.load(shard))  # lazy: nothing is read until evaluated
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))

    def quantized_here(path, module):
        if isinstance(quant.get(path), dict):
            return quant[path]
        return hasattr(module, "to_quantized") and f"{path}.scales" in everything

    nn.quantize(model, group_size=quant["group_size"], bits=quant["bits"],
                mode=quant.get("mode", "affine"), class_predicate=quantized_here)
    small = model.sanitize({k: v for k, v in everything.items() if not _is_big(k)})
    wanted = {k for k, _ in tree_flatten(model.parameters()) if not _is_big(k)}
    if wanted != set(small):
        raise ValueError(f"weights differ: {sorted(wanted ^ set(small))[:5]}")
    model.load_weights(list(small.items()), strict=False)
    model.eval()
    mx.eval(list(small.values()))
    for i, layer in enumerate(model.layers):
        assert isinstance(layer.mlp.switch_mlp, SwitchGLU)
        _make_on_demand(layer.mlp.switch_mlp, f"model.layers.{i}.mlp.switch_mlp.", shards)
        if layer.ple is not None:
            for h, table in enumerate(layer.ple.ple_embedding.ngram_embedding):
                _make_on_demand(
                    table, f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}.", shards)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(common.RESULTS / "golden.json"))
    args = ap.parse_args()
    common.check_checkpoint()
    cases, tok = common.encode(common.CASES)
    model = build_reference_model(common.CHECKPOINT)
    result = common.header("stock mlx-lm reference")
    common.RESULTS.mkdir(exist_ok=True)
    for case in cases:
        tokens, stamps, hashes = common.generate(
            model, case["prompt_ids"], case["max_tokens"], case["temp"], case["seed"])
        result["cases"].append({"id": case["id"], "prompt_ids": case["prompt_ids"],
                                "tokens": tokens, "text": tok.decode(tokens),
                                "logits_sha256": hashes})
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
        print(case["id"], f"{stamps[-1] - stamps[0]:.0f}s", repr(tok.decode(tokens)), flush=True)
    print("reference written to", args.out)


if __name__ == "__main__":
    main()
