# Evidence

MacBook Air, Apple M5, 16 GB, macOS 27.2, `mlx==0.32.3`, mlx-lm main `3c5fda5c` +
`patches/mlx-lm-qwen4.patch`, checkpoint `mlx-community/Qwen4-35B-A3B-4bit-text` at the
revision in `scripts/model_pins.json`.

**Produced with the code in this repository:** `verify_identity_*.json` and `bench_*.json`.
**Produced with the author's lab tooling, which is not included:** the `lab_*.json` files and
the reference. The engine logic behind the lab files is the one in `engine/`; each file
lists its limits and the SHA-256 of the lab records it summarises.

| file | what it shows |
|---|---|
| `golden_stock_mlx_lm.json` | the independent reference: token IDs, text and per-step SHA-256 of the full log-probabilities from **stock mlx-lm modules on the unmodified checkpoint**, 9 cases. Produced by the lab version of `scripts/make_golden.py` (same reference code: stock modules, experts and n-gram tables loaded per call) |
| `verify_identity_slots32.json` | `scripts/verify_identity.py`: all 9 cases in both modes equal to the reference at every step |
| `verify_identity_slots48.json` | the same for the engine with 48-slot pools |
| `bench_slots32.json` | `scripts/bench.py --long`: paired decode A/B, direct vs aiistream, on a heated machine, plus time to first token for 1K/2K/4K-token prompts; MLX peak memory and swap in use |
| `lab_sustained_2026-12-07.json` | the sustained 15.7–16.9 tok/s and peak 22.7 tok/s figures: four processes A B B A, 6 minutes of load each, 12 prompts; +29% per prompt (12 of 12) over the predecessor build; GPU energy per token |
| `lab_prefill_2026-12-07.json` | time to first token with and without bulk prefill reads, 256–4,096-token prompts |
| `lab_pool_size_2026-12-07.json` | 32 vs 40 vs 48 slots, separate processes |
| `lab_combined_48_2026-12-07.json` | 48 slots with bulk prefill: identity, a 400-token decode at ~2.9K context equal step by step to plain streaming, MLX peak 8.0 GB |

Speed depends on heat and free RAM. Re-run `scripts/bench.py` to measure your own machine.
