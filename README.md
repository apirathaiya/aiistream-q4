# AiiStream Q4

**Run Qwen4-35B-A3B on a 16 GB MacBook Air at up to 22.7 tok/s, with output byte-identical to
stock mlx-lm in every tested case. No retraining, no reduced routing.**

AiiStream Q4 runs a 35-billion-parameter Mixture-of-Experts model on a laptop that cannot hold
it in memory. It uses **under 8 GB of RAM** for the model, small enough to be used with just
8 GB of RAM:
- the ~30 GB of routed-expert and n-gram-table weights stay on the Mac's internal SSD;
- for each generated token, the engine reads only what the model actually uses (long prompts
  are the exception: see [Performance notes](#performance-notes));
- what was used recently stays close at hand, so most reads never reach the SSD.

In all tested cases, for every generated token, the token ID **and the SHA-256 of all ~250K
log-probabilities** are identical to stock mlx-lm model code (patched to load this checkpoint,
see [Requirements](#requirements)) running the unmodified 4-bit weights. You can check this on
your own machine with one command.

*AiiStream is apirathaiya's expert-streaming engine. Each supported model ships as its own
release, and **Q4** is the Qwen4-35B-A3B release (the first was
[AiiStream Q3.6](https://github.com/apirathaiya/aiistream-q3.6)). By apirathaiya. Apache-2.0:
free for commercial and noncommercial use, with credit.*

> **Status: research release.** This is the engine plus the scripts to verify and benchmark
> it. It does not include a server. The Qwen4 support in mlx-lm used here comes from an
> unmerged pull request; see [Requirements](#requirements).

---

## At a glance

| | |
|---|---|
| Model | Qwen4-35B-A3B, `mlx-community` 4-bit text-only conversion (40 layers: 30 Gated DeltaNet + 10 sparse attention; 256 experts, top-8; 16 n-gram tables), pinned revision |
| Tested on | **MacBook Air, Apple M5, 16 GB**, internal SSD, macOS 27.2 |
| **Decode throughput, peak** | **22.7 tok/s** (best 62-token stretch, lab; the friendliest of 12 prompts, a Thai explanation) |
| **Decode throughput, sustained** | **15.7–16.9 tok/s** after 3 minutes of continuous load, limited by heat (lab measurement, 32-slot pools). With temperature held down it may reach **20 tok/s or more** |
| vs. plain on-demand streaming | **+94.5%** decode: 14.1 vs 7.2 tok/s, 6 of 6 prompts faster (`scripts/bench.py`, paired, after 2 minutes of heating, 5.3 GB of swap in use) |
| Long prompts | time to first token **−34% to −43%** vs plain streaming prefill (`bench.py --long`; 4,096 tokens: 23.0 → 13.2 s). Lab, less memory pressure: −38% to −42%, 16.7 → 10.1 s |
| Memory | **Under 8 GB.** MLX peak **4.3 GB** for short prompts, **6.9 GB** at ~3K tokens, **7.2 GB** after a 4K-token prompt (32-slot pools) |
| Output | **byte-identical** to stock mlx-lm model code on the unmodified checkpoint in the 9 tested cases: every token and every step's full log-probabilities, greedy and seeded sampling, prompts of 7 to 2,874 tokens |
| Routing | unchanged top-8: no expert skipping, no top-k reduction, no substitute experts |
| Training | none |

## Highlights

- **A 35B MoE model in under 8 GB of model memory**, with about 30 GB of its weights left on
  the SSD.
- **About twice as fast as plain on-demand streaming** (14.1 vs 7.2 tok/s), and still about
  1.7 times as fast during a long decode after a ~2.9K-token prompt (13.4–13.7 vs 7.8–8.0
  tok/s, 48-slot pools, lab).
- **Answers start about 40% sooner** on long prompts.
- **Exactness you can check, not just matching text:** the full log-probability vector of every
  generated token is compared, greedy and seeded.
- **About 20% less GPU energy per token** than the engine's predecessor build (lab).
- **Small and self-contained:** a few hundred lines of Python and one C file built with the
  system compiler; the toy tests run without downloading the model.

## How it works (overview)

Each generated token passes through 40 MoE layers, and each layer uses 8 of its 256 experts.
AiiStream Q4 combines:

1. **Selective streaming.** Attention, routers and shared weights stay in memory. Routed
   experts and n-gram table rows are read from the SSD only when the model selects them.
2. **A small working set per layer.** Each layer keeps its most recently used experts in
   memory the GPU reads directly. Most of the 8 experts a token needs are already there.
3. **GPU and Python work overlap.** Each layer's expert work is handed to the GPU at once,
   so the GPU computes while the next layer is prepared. Missing experts are read by native
   worker threads straight into place, with no extra copies.
4. **Long prompts read in bulk.** When a prompt is long enough that a layer needs all its
   experts, they are read in large pieces, the next layer's while this one computes.
5. **Exactness checks.** Every change was accepted only if every step's log-probabilities
   stayed byte-identical to the stock reference, and the included scripts let you re-check
   that yourself.

The model's own router makes every decision. The engine only decides where expert bytes live
and when they are read.

## Quick start

```bash
git clone https://github.com/apirathaiya/aiistream-q4.git && cd aiistream-q4
scripts/setup_env.sh          # .venv with mlx 0.32.3 and mlx-lm 3c5fda5c + the Qwen4 patch
scripts/download_model.sh     # ~32 GB; pinned revision, every file SHA-256-verified
source .venv/bin/activate
python -m unittest discover tests     # toy model, no download needed: engine == stock, bit for bit
```

Use it from Python:

```python
import sys; sys.path.insert(0, "engine")
from aiistream_q4_model import build_streaming_model
from aiistream_q4_engine import Engine
from mlx_lm import stream_generate
from mlx_lm.utils import load_tokenizer

model, reader = build_streaming_model("model/checkpoint")
engine = Engine(model, reader, slots=32)   # 48 is faster if you have the RAM; see below
engine.use("aiistream")                    # "direct" = plain on-demand streaming
tok = load_tokenizer("model/checkpoint")
for r in stream_generate(model, tok, "Explain MoE models in one paragraph.", max_tokens=200):
    print(r.text, end="", flush=True)
```

## Check the claims on your machine

```bash
python scripts/verify_identity.py          # 9 cases x 2 modes vs the stock reference (~5 min)
python scripts/verify_identity.py --slots 48 --modes aiistream
python scripts/bench.py --long             # paired A/B: direct vs aiistream, plus long-prompt TTFT (~20 min)
python scripts/make_golden.py              # optional: rebuild the stock reference yourself (slow)
```

## Performance notes

- **Peak and sustained: the difference is heat.** The 22.7 tok/s peak is a best case. Within
  about a minute of continuous generation the machine heats up, the GPU clock drops (about
  1,400 MHz → 900–1,300 MHz in the lab) and speed drops with it; a few minutes of rest restores
  it. If the temperature can be kept under control, 20 tok/s or more may be within reach. Short
  benchmarks on a cool machine read 15–19 tok/s; use the sustained figure for planning.
  `bench.py` heats the machine for two minutes before it measures.
- **GPU energy per token.** In the lab, the engine used about 20% less GPU energy per token
  than its predecessor. On a laptop this probably helps it hold its speed; that link
  was not isolated, and temperature and CPU energy were not measured.
- **Where a token's time goes now** (lab profile, cool machine, ~65 ms): waiting for the GPU
  about 34 ms, waiting for the experts that were not in memory about 23 ms (likely bounded by
  SSD read speed), host work such as building the computation graph about 8 ms.
- **Free RAM matters.** macOS caches model files, and the engine benefits from it. With
  memory-heavy apps open, or when the system is swapping, speed drops.
- **Long prompts read every expert.** A prompt chunk of 128 tokens or more makes mlx-lm use a
  kernel that is chosen by the size of the whole expert set, so byte identity requires all
  ~18 GB of experts per 2,048-token chunk. Time to first token on long prompts is bounded by
  SSD speed.
- **The first request after a reboot is slower** while the file cache warms up.
- **The 15.7–16.9 (lab, sustained) and 14.1 (`bench.py`) figures.** Both are measured on a
  heated machine. The lab figure comes from six minutes of continuous load per run with
  little else competing for memory. The `bench.py` figure was taken on the same machine with
  5.3 GB of swap in use and other apps open. The two also differ in prompts and run length;
  how much each factor contributes was not measured.
- **What `bench.py` measures.** In-process, no HTTP: time to first token, and decode
  throughput with the first token excluded. Generations are 64 tokens.

## Choosing the pool size

`slots` is the number of experts each layer keeps in memory (each ~1.77 MB, 40 layers).

| slots | pool memory | MLX peak, short prompt | MLX peak, ~3K-token prompt | decode vs 32 slots |
|---:|---:|---:|---:|---:|
| 32 (default) | ~2.3 GB | 4.3 GB | 6.9 GB | — |
| 48 | ~3.4 GB | 5.4 GB | 8.0 GB | **+6.7%** (lab) |

Keep 32 when other apps need the memory; consider 48 on a 16 GB Mac that is mostly running
this. Long prompts add about 0.9 GB while they are processed (two whole-stack buffers). Swap
growth with 48 slots was within bounds in the pool-size runs (short prompts), but was **not
measured per process together with long prompts**.

## When to use AiiStream Q4

- You want Qwen4-35B-A3B **exactly as converted** on a 16 GB Mac, or you want to keep RAM free
  on a bigger one.
- You need **reproducible** outputs: evaluations, regression tests, or seeded sampling that
  must match a reference, step by step.
- You want a base to build your own local service on.

## When not to use it

- You need a ready-made server. This release has none.
- You have 48 GB or more and only want speed. Keeping the model resident is expected to be
  faster (not compared here).
- You accept modified outputs for speed. Approaches that use fewer experts are designed to
  trade exactness for speed (not compared here).
- You need batched, multi-user generation. Only batch size 1 was verified.
- You are not on Apple Silicon. It is MLX-only.

## Limitations

- **Identical to stock mlx-lm, not to Qwen's reference code.** The reference is mlx-lm's
  Qwen4 model code (main `3c5fda5c` plus the checkpoint and config changes of the unmerged
  pull request [#2140](https://github.com/ml-explore/mlx-lm/pull/2140)). When that pull
  request lands, re-run `scripts/verify_identity.py`.
- **One machine.** All figures come from one MacBook Air M5 16 GB, on one day, with other
  software running. The shipped reference was produced on an M5; on another chip, if
  `verify_identity.py` reports a difference, rebuild the reference there with
  `make_golden.py`.
- **Not yet covered:** hour-long sessions, very long contexts, batch sizes above 1, Macs with
  less than 16 GB.
- **Text only.** The checkpoint has no vision encoder and no MTP head.
- **Not independently reviewed.**

## FAQ

**Is the output really identical, or just close?**
- **Identical:** for every generated token, the same token ID and the same SHA-256 of the
  float32 log-probabilities over the whole vocabulary, as stock mlx-lm on the unmodified
  checkpoint.
- **The reference is independent of the engine.** `scripts/make_golden.py` runs mlx-lm's own
  modules with all 256 experts of each layer, loaded layer by layer to fit in 16 GB, and
  never imports the engine. Its output is `evidence/golden_stock_mlx_lm.json`.
- **Coverage:** greedy and seeded (temperature 0.7) sampling; English, Thai and code; prompts
  up to ~3K tokens, which reach the model's sparse-attention regime and the bulk prefill path.
- **The engine draws no random numbers**, so seeded sampling follows the same random sequence
  as stock mlx-lm (a toy test checks this).

**Does it wear out the SSD?**
The engine only reads the model files, and reads do not meaningfully wear flash. Like any
memory-heavy program, it can make macOS use swap when RAM is tight, which does write to the
SSD.

**Can I switch the engine off?**
Yes: `engine.use("direct")` gives plain on-demand streaming. Both modes produce identical
output.

## Requirements

- macOS on Apple Silicon. Measured on a 16 GB MacBook Air M5.
- ~32 GB of free SSD space.
- Python 3.12+, git, and Xcode Command Line Tools (`clang` builds the small native loader on
  first use).
- `mlx==0.32.3` and mlx-lm main `3c5fda5c` with `patches/mlx-lm-qwen4.patch`, both set up by
  `scripts/setup_env.sh`. Other versions are not verified for byte identity.

## Layout

```
engine/     the streaming model, the engine and its native loader (qio.c)
scripts/    setup_env.sh, download_model.sh, verify_identity.py, bench.py, make_golden.py
tests/      toy-model tests (no download)
patches/    the mlx-lm patch for Qwen4 checkpoints
evidence/   the stock reference and measurement outputs (see evidence/README.md)
model/      downloaded checkpoint (not in git)
```

## License

**Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

- **Free to use, modify and redistribute, including commercially.**
- **Credit is required.** If you distribute AiiStream Q4 or a work based on it, keep the
  [`NOTICE`](NOTICE) file (Apache-2.0 §4(d)) and credit "AiiStream Q4 by apirathaiya" in your
  documentation or credits.
- **Model weights are not included.** They are downloaded from Hugging Face under their own
  license (Apache-2.0 for this conversion).
- `patches/mlx-lm-qwen4.patch` is mlx-lm code under the MIT License (see `NOTICE`).

## Citation

```bibtex
@software{aiistream_q4_2026,
  title  = {AiiStream Q4: Byte-Identical SSD Expert Streaming for Qwen4-35B-A3B on a 16 GB MacBook Air},
  author = {{apirathaiya}},
  year   = {2026},
  url    = {https://github.com/apirathaiya/aiistream-q4}
}
```
