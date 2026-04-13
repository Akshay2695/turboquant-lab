import argparse
import time

import mlx.core as mx
from mlx_lm import load

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache, cache_nbytes


def _decode_loop(model, tokens: mx.array, *, n_new: int, mode: str, bits: int):
    head_dim = infer_head_dim(model)
    cache = make_cache(model, mode, bits=bits, head_dim=head_dim)

    mx.eval(model.parameters())

    t0 = time.perf_counter()
    logits = model(tokens, cache=cache)
    mx.eval(logits)
    prefill_tps = tokens.shape[1] / (time.perf_counter() - t0)

    next_token = mx.argmax(logits[0, -1], keepdims=True)

    t0 = time.perf_counter()
    if mode == "none":
        full = tokens
        for _ in range(n_new - 1):
            full = mx.concatenate([full, next_token[None, :]], axis=1)
            logits = model(full, cache=None)
            next_token = mx.argmax(logits[0, -1], keepdims=True)
            mx.eval(next_token)
    else:
        for _ in range(n_new - 1):
            logits = model(next_token[None, :], cache=cache)
            next_token = mx.argmax(logits[0, -1], keepdims=True)
            mx.eval(next_token)

    decode_tps = (n_new - 1) / (time.perf_counter() - t0)

    cache_mb = cache_nbytes(cache) / 1e6

    return prefill_tps, decode_tps, cache_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--prompt", default="Explain KV caching in transformers. Start with attention, then explain prefill vs decode.")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--bits", type=int, default=3)
    args = ap.parse_args()

    model, tokenizer = load(args.model)
    tokens = mx.array([tokenizer.encode(args.prompt)])

    configs = [
        ("none", "No cache"),
        ("fp16", "FP16 KV cache"),
        ("polar", f"PolarQuant KV cache ({args.bits}-bit)"),
    ]

    print(f"Model: {args.model}")
    print(f"Prompt tokens: {tokens.shape[1]} | Decode tokens: {args.new}")
    print("\nMethod | Prefill (tok/s) | Decode (tok/s) | Cache (MB)")
    print("-" * 60)

    for mode, label in configs:
        prefill, decode, cache_mb = _decode_loop(model, tokens, n_new=args.new, mode=mode, bits=args.bits)
        print(f"{label:<28} {prefill:>12.0f} {decode:>15.1f} {cache_mb:>11.2f}")


if __name__ == "__main__":
    main()
