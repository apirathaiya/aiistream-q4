#!/usr/bin/env python3
"""Paired A/B benchmark: direct (plain on-demand streaming) vs aiistream, in one process.

A fanless Mac slows down within a minute or two of continuous load, so the run first heats
the machine (--heat seconds of untimed generation on other prompts). Then, per prompt: one
untimed warm-up, then the two modes in mirrored order (A B B A, the starting mode
alternating by prompt), each from emptied pools. Per run:
  - ttft_s: time to first token;
  - decode_tok_s: (tokens - 1) / (time of last token - time of first token).
It FAILS if the two modes ever produce different token IDs.

--long adds time-to-first-token for long prompts (1024/2048/4096 tokens), same order.

    python scripts/bench.py                       # ~12 min
    python scripts/bench.py --slots 48 --long
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import mlx.core as mx

import _common as common
import aiistream_q4_engine as engine
import aiistream_q4_model as streaming

PROMPTS = {
    "essay": "Write a detailed essay about the history of the printing press and its effects "
             "on European society.\n\n",
    "code": "def merge_intervals(intervals):\n    \"\"\"Merge overlapping intervals and explain "
            "the algorithm.\"\"\"\n",
    "thai": "อธิบายการทำงานของระบบสุริยะอย่างละเอียด สำหรับนักเรียนมัธยม\n\n",
    "mail": "Draft a polite email asking a professor for a two week extension on a lab report, "
            "explaining that the equipment failed.\n\n",
    "math": "Solve step by step: a train travels 180 km at one speed and returns 20 km/h "
            "faster, saving one hour. Find both speeds.\n\n",
    "story": "Write the opening chapter of a mystery set in a lighthouse.\n\n",
}
HEAT = [
    "Describe the water cycle in detail for a school textbook.\n\n",
    "Explain how a bill becomes a law, with each stage.\n\n",
    "List and compare five renewable energy sources.\n\n",
]
MODES = ("direct", "aiistream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--heat", type=float, default=120)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--long", action="store_true", help="also time long-prompt prefill")
    args = ap.parse_args()
    common.check_checkpoint()
    cases, _ = common.encode([{"id": k, "prompt": v} for k, v in PROMPTS.items()]
                             + [{"id": f"heat{i}", "prompt": p} for i, p in enumerate(HEAT)])
    timed, heat = cases[:len(PROMPTS)], cases[len(PROMPTS):]
    swap_before = common.swap_used_mb()
    model, reader = streaming.build_streaming_model(common.CHECKPOINT)
    eng = engine.Engine(model, reader, slots=args.slots)

    def run(mode, ids, tokens):
        eng.use(mode)  # empties the pools
        out, stamps, _ = common.generate(model, ids, tokens, hashes=False)
        return out, {"ttft_s": round(stamps[1] - stamps[0], 3),
                     "decode_tok_s": round((len(stamps) - 2) / (stamps[-1] - stamps[1]), 2)}

    print(f"heating for {args.heat:.0f} s ...", flush=True)
    until, i = time.time() + args.heat, 0
    while time.time() < until:
        run("aiistream", heat[i % len(heat)]["prompt_ids"], args.tokens)
        i += 1

    report = common.header(f"bench (slots {args.slots})")
    report.update(tokens=args.tokens, heat_s=args.heat, runs=[], long=[])
    for n, case in enumerate(timed):
        run(MODES[n % 2], case["prompt_ids"], args.tokens)  # warm-up, untimed
        order = MODES if n % 2 == 0 else MODES[::-1]
        seen = set()
        for mode in order + order[::-1]:
            tokens, row = run(mode, case["prompt_ids"], args.tokens)
            seen.add(tuple(tokens))
            report["runs"].append({"prompt": case["id"], "mode": mode, **row})
            print(f"{case['id']:6s} {mode:9s} {row}", flush=True)
        if len(seen) != 1:
            sys.exit(f"FAIL: {case['id']}: the modes produced different tokens")

    if args.long:
        text = "\n\n".join(c["prompt"] for c in common.CASES if c["group"] == "long")
        [long_case], _ = common.encode([{"id": "long", "prompt": text}])
        ids = long_case["prompt_ids"]
        while len(ids) < 4096:
            ids = ids + ids
        for length in (1024, 2048, 4096):
            for mode in MODES + MODES[::-1]:
                _, row = run(mode, ids[:length], 8)
                report["long"].append({"prompt_tokens": length, "mode": mode,
                                       "ttft_s": row["ttft_s"]})
                print(f"{length:5d} {mode:9s} ttft {row['ttft_s']} s", flush=True)

    def per_prompt(mode, key):
        return {p: statistics.mean(r[key] for r in report["runs"]
                                   if r["prompt"] == p and r["mode"] == mode) for p in PROMPTS}

    direct, fast = per_prompt("direct", "decode_tok_s"), per_prompt("aiistream", "decode_tok_s")
    gains = [fast[p] / direct[p] - 1 for p in PROMPTS]
    report["summary"] = {
        "decode_tok_s_median": {"direct": round(statistics.median(direct.values()), 2),
                                "aiistream": round(statistics.median(fast.values()), 2)},
        "paired_gain_median_pct": round(statistics.median(gains) * 100, 1),
        "prompts_faster": f"{sum(g > 0 for g in gains)} of {len(gains)}",
        "tokens_identical": True,
        "mlx_peak_mb": round(mx.get_peak_memory() / 1e6),
        "swap_used_mb": {"before": swap_before, "after": common.swap_used_mb()},
    }
    if report["long"]:
        report["summary"]["long_prompt_ttft_s"] = {
            length: {m: statistics.mean(r["ttft_s"] for r in report["long"]
                                        if r["prompt_tokens"] == length and r["mode"] == m)
                     for m in MODES} for length in (1024, 2048, 4096)}
    eng.close()
    reader.close()
    common.RESULTS.mkdir(exist_ok=True)
    out = common.RESULTS / f"bench_slots{args.slots}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
