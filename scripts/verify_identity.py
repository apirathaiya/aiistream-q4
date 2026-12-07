#!/usr/bin/env python3
"""Verify the central claim on your machine: output identical to stock mlx-lm.

Runs the 9 cases of scripts/cases.json (greedy and seeded temperature 0.7; short prompts,
a 0.2K-token prompt and two ~2-3K-token prompts that reach the model's sparse-attention
regime and the whole-stack prefill) in each engine mode and requires, for every case and
every generated token, the same token ID AND the same SHA-256 of the full-vocabulary
log-probabilities as the stock reference (evidence/golden_stock_mlx_lm.json, produced by
scripts/make_golden.py). Exit code 0 only if every step of every case matches.

    python scripts/verify_identity.py              # direct and aiistream, 32 slots (~5 min)
    python scripts/verify_identity.py --slots 48
"""
from __future__ import annotations

import argparse
import json
import sys

import mlx.core as mx

import _common as common
import aiistream_q4_engine as engine
import aiistream_q4_model as streaming


def compare(golden, got):
    fails = []
    if golden["prompt_ids"] != got["prompt_ids"]:
        return [f"{got['id']}: prompt token IDs differ (tokenizer files differ?)"]
    for field in ("tokens", "logits_sha256"):
        a, b = golden[field], got[field]
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            fails.append(f"{got['id']}: {field} differ from step {first}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(common.ROOT / "evidence" / "golden_stock_mlx_lm.json"))
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--modes", default="direct,aiistream")
    args = ap.parse_args()
    common.check_checkpoint()
    golden = {c["id"]: c for c in json.load(open(args.golden))["cases"]}
    cases, _ = common.encode(common.CASES)
    model, reader = streaming.build_streaming_model(common.CHECKPOINT)
    eng = engine.Engine(model, reader, slots=args.slots)
    report = common.header(f"verify_identity (slots {args.slots})")
    report.update(modes={}, failures=[])
    for mode in args.modes.split(","):
        eng.use(mode)
        rows = []
        for case in cases:
            tokens, stamps, hashes = common.generate(
                model, case["prompt_ids"], case["max_tokens"], case["temp"], case["seed"])
            got = {"id": case["id"], "prompt_ids": case["prompt_ids"], "tokens": tokens,
                   "logits_sha256": hashes}
            fails = compare(golden[case["id"]], got)
            report["failures"] += [f"{mode} {f}" for f in fails]
            rows.append({"id": case["id"], "steps": len(tokens), "equal": not fails,
                         "seconds": round(stamps[-1] - stamps[0], 1)})
            print(f"{mode:9s} {case['id']:16s} {'EQUAL' if not fails else 'DIFFERENT'}",
                  flush=True)
        report["modes"][mode] = {"cases": rows, "mlx_peak_mb": round(mx.get_peak_memory() / 1e6)}
    eng.close()
    reader.close()
    common.RESULTS.mkdir(exist_ok=True)
    out = common.RESULTS / f"verify_identity_slots{args.slots}.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    steps = sum(r["steps"] for m in report["modes"].values() for r in m["cases"])
    if report["failures"]:
        print("FAIL:", *report["failures"], sep="\n  ")
        sys.exit(1)
    print(f"PASS: {len(cases)} cases x {len(report['modes'])} modes, {steps} steps, every token "
          f"and every step's logits equal to the stock reference -> {out}")


if __name__ == "__main__":
    main()
