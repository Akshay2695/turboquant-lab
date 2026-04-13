import argparse

from benchmarks.bench_memory_speed import benchmark_memory, benchmark_speed
from benchmarks.bench_quality import compare_logits

_DEFAULT_MODELS = [
    "mlx-community/Qwen3.5-9B-MLX-4bit",
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=_DEFAULT_MODELS)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--new", type=int, default=50)
    args = ap.parse_args()

    for model_id in args.models:
        print(f"\n{'#'*70}")
        print(f"# {model_id}")
        print(f"{'#'*70}")
        compare_logits(model_id, bits=args.bits)
        benchmark_memory(model_id, bits=args.bits)
        benchmark_speed(model_id, bits=args.bits, n_tokens=args.new)
