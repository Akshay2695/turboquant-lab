import argparse
import time

import mlx.core as mx
from mlx_lm import load, generate

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache, cache_nbytes
from kv_cache_rag_lab.rag import build_index, retrieve, load_text_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--cache", choices=["none", "fp16", "polar"], default="fp16")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    files = load_text_files(args.docs)
    if not files:
        raise SystemExit(f"No .txt files found under: {args.docs}")

    index = build_index(files)

    model, tokenizer = load(args.model)
    head_dim = infer_head_dim(model)

    print(f"Model: {args.model}")
    print(f"Cache: {args.cache}")

    while True:
        q = input("\nQuestion (empty to exit): ").strip()
        if not q:
            break

        hits = retrieve(index, q, k=args.k)
        context = "\n\n".join(
            [f"[source={src} score={score:.3f}]\n{chunk}" for score, src, chunk in hits]
        )

        prompt = (
            "You are a helpful assistant. Answer the question using ONLY the provided sources. "
            "Cite sources using [source=...] tags.\n\n"
            f"SOURCES:\n{context}\n\n"
            f"QUESTION: {q}\n\n"
            "ANSWER:"
        )

        cache = make_cache(model, args.cache, bits=args.bits, head_dim=head_dim)

        t0 = time.perf_counter()
        out = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            cache=cache,
        )
        dt = time.perf_counter() - t0

        cache_mb = cache_nbytes(cache) / 1e6

        print(f"\n---\n{out}\n---")
        print(f"Time: {dt:.2f}s | Cache: {cache_mb:.2f} MB")


if __name__ == "__main__":
    main()
