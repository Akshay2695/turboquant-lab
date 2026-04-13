import argparse

import mlx.core as mx
from mlx_lm import load

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache, cache_nbytes


def _cosine(a: mx.array, b: mx.array) -> float:
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    num = mx.sum(a * b)
    den = (mx.linalg.norm(a) * mx.linalg.norm(b) + 1e-8)
    return float(num / den)


def compare_logits(model_id: str, *, bits: int = 3):
    model, tokenizer = load(model_id)
    head_dim = infer_head_dim(model)

    prompt = "The capital of France is"
    tokens = mx.array([tokenizer.encode(prompt)])

    fp16 = make_cache(model, "fp16", head_dim=head_dim)
    logits_fp16 = model(tokens, cache=fp16)[0, -1]
    mx.eval(logits_fp16)

    fp16_top5 = mx.argsort(logits_fp16)[-5:][::-1]
    mx.eval(fp16_top5)

    print(f"Model: {model_id}")
    print(f"Prompt: {prompt!r}\n")
    print(f"{'Method':<24} {'Cosine':>8} {'Top-1':>12} {'Cache MB':>10}")
    print("-" * 60)

    fp16_mb = cache_nbytes(fp16) / 1e6
    print(f"{'FP16 (baseline)':<24} {'1.0000':>8} {tokenizer.decode([int(fp16_top5[0])]):>12} {fp16_mb:>10.2f}")

    polar = make_cache(model, "polar", bits=bits, head_dim=head_dim)
    logits_polar = model(tokens, cache=polar)[0, -1]
    mx.eval(logits_polar)

    cos = _cosine(logits_fp16, logits_polar)
    polar_top5 = mx.argsort(logits_polar)[-5:][::-1]
    mx.eval(polar_top5)

    polar_mb = cache_nbytes(polar) / 1e6
    print(f"{f'PolarQuant {bits}-bit':<24} {cos:>8.4f} {tokenizer.decode([int(polar_top5[0])]):>12} {polar_mb:>10.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--bits", type=int, default=3)
    args = ap.parse_args()

    compare_logits(args.model, bits=args.bits)
