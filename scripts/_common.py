"""Shared by the scripts: paths, pinned revision, cases, one generation with per-step logits
hashes. No weight loading lives here, so the reference and the engine stay independent."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "model" / "checkpoint"
RESULTS = ROOT / "bench-results"
PINS = json.loads((ROOT / "scripts" / "model_pins.json").read_text())
CASES = json.loads((ROOT / "scripts" / "cases.json").read_text())
sys.path.insert(0, str(ROOT / "engine"))


def check_checkpoint():
    if not (CHECKPOINT / "config.json").exists():
        sys.exit("model/checkpoint is empty: run scripts/download_model.sh first")


def encode(cases):
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(CHECKPOINT)
    return [dict(c, prompt_ids=tok.encode(c["prompt"])) for c in cases], tok


def generate(model, prompt_ids, max_tokens, temp=0.0, seed=0, hashes=True):
    """Stock mlx-lm generation. Returns tokens, time stamps (start, then one per token) and
    the SHA-256 of each step's full-vocabulary float32 log-probabilities."""
    mx.random.seed(seed)
    tokens, kept, stamps = [], [], [time.perf_counter()]
    for token, logprobs in generate_step(mx.array(prompt_ids), model, max_tokens=max_tokens,
                                         sampler=make_sampler(temp)):
        stamps.append(time.perf_counter())
        tokens.append(int(token))
        kept.append(logprobs)
    digests = [hashlib.sha256(np.array(p.astype(mx.float32)).tobytes()).hexdigest()
               for p in kept] if hashes else []
    return tokens, stamps, digests


def header(producer):
    return {"producer": producer, "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__,
            "checkpoint": PINS["repo"], "revision": PINS["revision"],
            "machine": machine(), "cases": []}


def machine():
    def sysctl(name):
        return subprocess.run(["sysctl", "-n", name], capture_output=True,
                              text=True).stdout.strip()

    return {"chip": sysctl("machdep.cpu.brand_string"),
            "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
            "macos": subprocess.run(["sw_vers", "-productVersion"], capture_output=True,
                                    text=True).stdout.strip()}


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                         text=True).stdout
    return float(out.split("used = ")[1].split("M")[0])
