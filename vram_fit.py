#!/usr/bin/env python3
"""Estimate whether a local LLM fits in a given amount of VRAM.

The math is deliberately boring and auditable:

  weights  = parameters * bits_per_weight / 8
  KV cache = 2 * layers * kv_heads * head_dim * context * batch * kv_bytes
  total    = weights + KV cache + overhead

The factor 2 in the KV cache is one tensor for keys and one for values.
Grouped-query attention models cache only their KV heads, not every query
head, which is why kv_heads (not attention heads) belongs in the formula.

Bits-per-weight values for GGUF types are the file averages llama.cpp
publishes for Llama 3.1 8B in its quantize README. Real files vary a little
by model because mixed-precision recipes keep some tensors wider.
Idealised INT8/INT4 entries are the raw arithmetic floor with no scales
or metadata, included so you can see what the overhead costs.

All sizes are GiB (1 GiB = 2**30 bytes). An "8 GB" graphics card normally
exposes 8192 MiB, which is 8 GiB, while model files are often listed in
decimal GB. Mixing the two units is a common source of bad estimates.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

GIB = 1024 ** 3

# name -> (bits per weight, note)
QUANTS = {
    "fp16": (16.0, "16-bit floats (FP16 or BF16)"),
    "q8_0": (8.5008, "GGUF Q8_0, llama.cpp file average on Llama 3.1 8B"),
    "int8": (8.0, "ideal 8-bit floor, no scales or metadata"),
    "q6_k": (6.5633, "GGUF Q6_K, llama.cpp file average on Llama 3.1 8B"),
    "q5_k_m": (5.7036, "GGUF Q5_K_M, llama.cpp file average on Llama 3.1 8B"),
    "q4_k_m": (4.8944, "GGUF Q4_K_M, llama.cpp file average on Llama 3.1 8B"),
    "q4_k_s": (4.6672, "GGUF Q4_K_S, llama.cpp file average on Llama 3.1 8B"),
    "q3_k_m": (3.9960, "GGUF Q3_K_M, llama.cpp file average on Llama 3.1 8B"),
    "int4": (4.0, "ideal 4-bit floor, no scales or metadata"),
}

# Architecture presets taken from each model's published config values.
# params_b is total parameters in billions.
PRESETS = {
    "llama-3.1-8b": dict(params_b=8.03, layers=32, kv_heads=8, head_dim=128),
    "llama-3.2-3b": dict(params_b=3.21, layers=28, kv_heads=8, head_dim=128),
    "llama-3.2-1b": dict(params_b=1.24, layers=16, kv_heads=8, head_dim=64),
    "qwen2.5-7b": dict(params_b=7.62, layers=28, kv_heads=4, head_dim=128),
    "qwen2.5-14b": dict(params_b=14.77, layers=48, kv_heads=8, head_dim=128),
}


@dataclass
class Estimate:
    params_b: float
    quant: str
    bits_per_weight: float
    context: int
    batch: int
    layers: int
    kv_heads: int
    head_dim: int
    kv_bytes: float
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    total_gib: float
    gpu_gib: float
    headroom_gib: float
    verdict: str
    max_context_fitting: int


def weights_gib(params_b: float, bits_per_weight: float) -> float:
    return params_b * 1e9 * bits_per_weight / 8 / GIB


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int,
                       kv_bytes: float = 2.0) -> float:
    """Bytes of KV cache for one token in one sequence."""
    return 2 * layers * kv_heads * head_dim * kv_bytes


def kv_gib(layers: int, kv_heads: int, head_dim: int, context: int,
           batch: int = 1, kv_bytes: float = 2.0) -> float:
    return kv_bytes_per_token(layers, kv_heads, head_dim, kv_bytes) \
        * context * batch / GIB


def estimate(params_b: float, quant: str = "q4_k_m", context: int = 4096,
             layers: int = 32, kv_heads: int = 8, head_dim: int = 128,
             batch: int = 1, kv_bytes: float = 2.0,
             overhead_gib: float = 0.5, gpu_gib: float = 8.0) -> Estimate:
    if quant not in QUANTS:
        raise ValueError(f"unknown quant {quant!r}; choose from {sorted(QUANTS)}")
    if params_b <= 0 or context <= 0 or batch <= 0 or gpu_gib <= 0:
        raise ValueError("params, context, batch and gpu size must be positive")
    bits = QUANTS[quant][0]
    w = weights_gib(params_b, bits)
    kv = kv_gib(layers, kv_heads, head_dim, context, batch, kv_bytes)
    total = w + kv + overhead_gib
    headroom = gpu_gib - total
    if headroom < 0:
        verdict = "does not fit"
    elif headroom < 0.5:
        verdict = "tight"
    else:
        verdict = "fits"
    per_token = kv_bytes_per_token(layers, kv_heads, head_dim, kv_bytes) * batch
    room_for_kv = (gpu_gib - w - overhead_gib) * GIB
    max_ctx = max(0, int(room_for_kv // per_token)) if per_token else 0
    return Estimate(
        params_b=params_b, quant=quant, bits_per_weight=bits,
        context=context, batch=batch, layers=layers, kv_heads=kv_heads,
        head_dim=head_dim, kv_bytes=kv_bytes,
        weights_gib=round(w, 3), kv_gib=round(kv, 3),
        overhead_gib=overhead_gib, total_gib=round(total, 3),
        gpu_gib=gpu_gib, headroom_gib=round(headroom, 3),
        verdict=verdict, max_context_fitting=max_ctx,
    )


def arch_from_hf_config(config: dict) -> dict:
    """Pull KV-cache architecture fields out of a Hugging Face config.json.

    Parameter count is not in config.json, so it is not guessed here.
    """
    layers = config.get("num_hidden_layers") or config.get("n_layer")
    heads = config.get("num_attention_heads") or config.get("n_head")
    kv_heads = config.get("num_key_value_heads") or heads
    hidden = config.get("hidden_size") or config.get("n_embd")
    head_dim = config.get("head_dim")
    if head_dim is None:
        if not hidden or not heads:
            raise ValueError("config lacks head_dim and hidden_size/heads")
        head_dim = hidden // heads
    if not layers or not kv_heads:
        raise ValueError("config lacks layer or KV head counts")
    return dict(layers=int(layers), kv_heads=int(kv_heads),
                head_dim=int(head_dim))


def format_estimate(e: Estimate) -> str:
    lines = [
        f"model        {e.params_b:g}B params at {e.quant} "
        f"({e.bits_per_weight:g} bits/weight)",
        f"context      {e.context:,} tokens, batch {e.batch}, "
        f"KV {e.kv_bytes:g} bytes/value",
        f"weights      {e.weights_gib:6.2f} GiB",
        f"KV cache     {e.kv_gib:6.2f} GiB  "
        f"({e.layers} layers x {e.kv_heads} KV heads x {e.head_dim} head dim)",
        f"overhead     {e.overhead_gib:6.2f} GiB  (runtime, activations, buffers)",
        f"total        {e.total_gib:6.2f} GiB on a {e.gpu_gib:g} GiB card",
        f"verdict      {e.verdict} ({e.headroom_gib:+.2f} GiB headroom)",
        f"max context  {e.max_context_fitting:,} tokens at this quant and batch",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Estimate local LLM VRAM: weights + KV cache + overhead.")
    p.add_argument("--preset", choices=sorted(PRESETS),
                   help="known architecture; overrides layers/kv-heads/head-dim")
    p.add_argument("--params", type=float,
                   help="parameters in billions, e.g. 8.03")
    p.add_argument("--quant", default="q4_k_m", choices=sorted(QUANTS))
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--kv-bytes", type=float, default=2.0,
                   help="bytes per cached value: 2 for FP16, 1 for FP8/Q8 cache")
    p.add_argument("--overhead", type=float, default=0.5,
                   help="GiB reserved for runtime and activations")
    p.add_argument("--gpu", type=float, default=8.0, help="GPU memory in GiB")
    p.add_argument("--config", help="path to a Hugging Face config.json "
                                    "for layers/KV heads/head dim")
    p.add_argument("--table", action="store_true",
                   help="weights-only table for 1B/3B/7B/8B/14B across quants")
    p.add_argument("--json", action="store_true", help="emit JSON")
    args = p.parse_args(argv)

    if args.table:
        rows = []
        for params in (1, 3, 7, 8, 14):
            row = {"params_b": params}
            for q in ("fp16", "q8_0", "q4_k_m", "int4"):
                row[q] = round(weights_gib(params, QUANTS[q][0]), 2)
            rows.append(row)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print("weights only, GiB (add KV cache and overhead before deciding)")
            print(f"{'params':>7} {'FP16':>7} {'Q8_0':>7} {'Q4_K_M':>7} {'INT4 ideal':>10}")
            for r in rows:
                print(f"{r['params_b']:>6}B {r['fp16']:>7.2f} {r['q8_0']:>7.2f} "
                      f"{r['q4_k_m']:>7.2f} {r['int4']:>10.2f}")
        return 0

    arch = dict(layers=args.layers, kv_heads=args.kv_heads,
                head_dim=args.head_dim)
    params = args.params
    if args.preset:
        preset = PRESETS[args.preset]
        arch = {k: preset[k] for k in ("layers", "kv_heads", "head_dim")}
        if params is None:
            params = preset["params_b"]
    if args.config:
        with open(args.config) as f:
            arch = arch_from_hf_config(json.load(f))
    if params is None:
        p.error("give --params or --preset")

    e = estimate(params, quant=args.quant, context=args.context,
                 batch=args.batch, kv_bytes=args.kv_bytes,
                 overhead_gib=args.overhead, gpu_gib=args.gpu, **arch)
    print(json.dumps(asdict(e), indent=2) if args.json else format_estimate(e))
    return 0 if e.verdict != "does not fit" else 1


if __name__ == "__main__":
    sys.exit(main())
