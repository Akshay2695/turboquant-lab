import argparse
import time

import mlx.core as mx
from mlx_lm import load

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache, cache_nbytes, cache_kv_nbytes


def benchmark_memory(model_id: str, *, bits: int = 3):
    print(f"\n{'='*70}")
    print(f"Memory Benchmark: {model_id}")
    print(f"{'='*70}")

    model, tokenizer = load(model_id)
    head_dim = infer_head_dim(model)

    base = "The quick brown fox jumps over the lazy dog. "
    seq_lens = [128, 512, 1024]

    print(f"head_dim={head_dim}\n")
    print(f"{'Seq':>6} | {'FP16 KB':>9} | {'Polar KB':>9} | {'ratio':>8} | {'FP16 KV KB':>11} | {'Polar KV KB':>11} | {'KV ratio':>8}")
    print("-" * 90)

    for target_len in seq_lens:
        text = base * (target_len // 10 + 1)
        tokens = mx.array([tokenizer.encode(text)[:target_len]])
        actual_len = tokens.shape[1]

        fp16 = make_cache(model, "fp16", head_dim=head_dim)
        model(tokens, cache=fp16)
        fp16_kb = cache_nbytes(fp16) / 1024
        fp16_kv_kb = cache_kv_nbytes(fp16) / 1024

        polar = make_cache(model, "polar", bits=bits, head_dim=head_dim)
        model(tokens, cache=polar)
        polar_kb = cache_nbytes(polar) / 1024
        polar_kv_kb = cache_kv_nbytes(polar) / 1024

        ratio = (fp16_kb / max(polar_kb, 0.1))
        kv_ratio = (fp16_kv_kb / max(polar_kv_kb, 0.1))
        print(f"{actual_len:>6} | {fp16_kb:>9.0f} | {polar_kb:>9.0f} | {ratio:>7.1f}x | {fp16_kv_kb:>11.0f} | {polar_kv_kb:>11.0f} | {kv_ratio:>7.1f}x")


def benchmark_speed(model_id: str, *, bits: int = 3, n_tokens: int = 50):
    print(f"\n{'='*70}")
    print(f"Speed Benchmark: {model_id}")
    print(f"{'='*70}")

    model, tokenizer = load(model_id)
    head_dim = infer_head_dim(model)

    prompt = (
        "Write a detailed explanation of KV caching in transformers. "
        "Explain prefill vs decode and why KV cache reduces compute."
    )
    tokens = mx.array([tokenizer.encode(prompt)])
    prompt_len = tokens.shape[1]

    configs = [
        ("none", "No cache"),
        ("fp16", "FP16"),
        ("polar", f"Polar {bits}-bit"),
    ]

    print(f"Prompt: {prompt_len} tokens, generating {n_tokens} tokens\n")
    print(f"{'Method':<12} | {'Prefill':>10} | {'Decode':>10} | {'Cache MB':>10}")
    print("-" * 52)

    for mode, label in configs:
        cache = make_cache(model, mode, bits=bits, head_dim=head_dim)
        mx.eval(model.parameters())

        t0 = time.perf_counter()
        logits = model(tokens, cache=cache)
        mx.eval(logits)
        prefill = prompt_len / (time.perf_counter() - t0)

        next_token = mx.argmax(logits[0, -1], keepdims=True)

        t0 = time.perf_counter()
        if mode == "none":
            full = tokens
            for _ in range(n_tokens - 1):
                full = mx.concatenate([full, next_token[None, :]], axis=1)
                logits = model(full, cache=None)
                next_token = mx.argmax(logits[0, -1], keepdims=True)
                mx.eval(next_token)
        else:
            for _ in range(n_tokens - 1):
                logits = model(next_token[None, :], cache=cache)
                next_token = mx.argmax(logits[0, -1], keepdims=True)
                mx.eval(next_token)

        decode = (n_tokens - 1) / (time.perf_counter() - t0)
        cache_mb = cache_nbytes(cache) / 1e6
        cache_kv_mb = cache_kv_nbytes(cache) / 1e6

        print(f"{label:<12} | {prefill:>8.0f} t/s | {decode:>8.1f} t/s | {cache_mb:>7.2f} ({cache_kv_mb:>7.2f} KV)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--new", type=int, default=50)
    args = ap.parse_args()

    benchmark_memory(args.model, bits=args.bits)
    benchmark_speed(args.model, bits=args.bits, n_tokens=args.new)
