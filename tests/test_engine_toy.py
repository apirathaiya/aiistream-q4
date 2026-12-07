"""Toy Qwen4 written as a real checkpoint (no download): the engine in both modes and in
both loaders must give logits bit-identical to the fully resident stock mlx-lm model while
its pools hit, miss and evict, across requests, and through the whole-stack prefill.

    python -m unittest discover tests"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models import qwen4_exp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import aiistream_q4_engine as engine  # noqa: E402
import aiistream_q4_model as streaming  # noqa: E402

QUANT = {"group_size": 64, "bits": 4, "mode": "affine"}
CONFIG = {
    "model_type": "qwen4_moe",
    "quantization": QUANT,
    "text_config": {
        "hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 256, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        "eos_token_id": 1, "num_experts": 16, "num_experts_per_tok": 4,
        "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 64,
        "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4, "hc_count": 4,
        "hc_lowrank": 64, "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 64,
        "indexer_budget": 16, "indexer_compress_ratio": 4, "ngram_size": 3,
        "heads_per_ngram": 2, "ngram_vocab_size_base": 101, "ple_embed_dim": 256,
        "ple_layer_ids": [2], "full_attention_interval": 4,
    },
}


def make_toy(directory):
    """Write a random quantized toy checkpoint; return the resident stock model."""
    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(copy.deepcopy(CONFIG)))
    nn.quantize(model, class_predicate=lambda path, m: (
        hasattr(m, "to_quantized") and not path.endswith("mlp.gate")
        and _in_dims(m) % 64 == 0), **QUANT)
    # bfloat16 floats, like the real checkpoint.
    model.update(_tree(model, lambda a: a.astype(mx.bfloat16)
                       if mx.issubdtype(a.dtype, mx.floating) else a))
    model.eval()
    mx.eval(model.parameters())
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(Path(directory) / "model-00001-of-00001.safetensors"), weights)
    (Path(directory) / "config.json").write_text(json.dumps(CONFIG))
    return model


def _in_dims(module):
    if isinstance(module, nn.Embedding):
        return module.weight.shape[-1]
    return module.weight.shape[-1]


def _tree(model, fn):
    from mlx.utils import tree_map
    return tree_map(fn, model.parameters())


def forward_steps(model, prompt, steps):
    """Prefill, then feed fixed tokens one at a time; return all logits."""
    cache = model.make_cache()
    out = [np.array(model(mx.array([prompt]), cache=cache).astype(mx.float32))]
    for token in steps:
        out.append(np.array(model(mx.array([[token]]), cache=cache).astype(mx.float32)))
    return out


class Engine(unittest.TestCase):
    def check(self, use_native):
        with tempfile.TemporaryDirectory() as tmp:
            stock = make_toy(tmp)
            model, reader = streaming.build_streaming_model(tmp)
            eng = engine.Engine(model, reader, slots=8, use_native=use_native)  # 16 experts
            try:
                for mode in ("direct", "aiistream"):
                    eng.use(mode)
                    eng.state.hits = eng.state.misses = 0
                    for request in range(3):  # pools keep their contents across requests
                        # 30 and 70 prompt tokens: both take the whole-stack prefill path
                        prompt = [(7 * i + 3 + request) % 250 + 2
                                  for i in range(30 if request < 2 else 70)]
                        steps = [(11 * i + 5 * request) % 250 + 2 for i in range(40)]
                        expected = forward_steps(stock, prompt, steps)
                        got = forward_steps(model, prompt, steps)
                        for i, (a, b) in enumerate(zip(expected, got)):
                            self.assertTrue(np.array_equal(a, b), f"{mode} {request} step {i}")
                    if mode == "aiistream":
                        self.assertGreater(eng.state.hits, 0)
                        self.assertGreater(eng.state.misses, 0)
                        self.assertIsNotNone(eng.state.stacks.sets, "stack prefill not used")
                # a short prompt takes the plain prefill path
                a, b = forward_steps(stock, [5, 9], [7, 8]), forward_steps(model, [5, 9], [7, 8])
                self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
            finally:
                eng.close()
                reader.close()

    def test_native_loader(self):
        self.check(use_native=True)

    def test_python_loader(self):
        self.check(use_native=False)

    def test_random_state_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_toy(tmp)
            model, reader = streaming.build_streaming_model(tmp)
            eng = engine.Engine(model, reader, slots=8)
            try:
                eng.use("aiistream")
                mx.random.seed(3)
                before = np.array(mx.random.state[0])
                forward_steps(model, [5, 9, 11] * 12, [7, 8, 9])
                self.assertTrue(np.array_equal(before, np.array(mx.random.state[0])))
            finally:
                eng.close()
                reader.close()


if __name__ == "__main__":
    unittest.main()
