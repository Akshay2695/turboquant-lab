# turboquant-lab

A learning-first repo to understand KV caching in practice on Apple Silicon (MLX), plus an understandable compressed KV-cache variant (PolarQuant-only).

This repo is designed to be:

- easy to run and benchmark
- easy to read (minimal abstractions)
- easy to contribute to (tests + benchmark suite)

## Results

Measured with `benchmarks/bench_full.py` on Apple Silicon (MLX). Numbers depend on hardware, prompt length, and context.

> **Note:** Models like Qwen3.5 mix full-attention layers with linear attention / SSM layers; PolarQuant compresses only the KV-cache layers. Pure-attention models (Qwen3-4B) show the cleanest compression ratios since every layer is a full KV cache.

### Qwen3-4B-Instruct-2507 · pure full-attention · 36 layers × head_dim 128

| Method | Seq 1024 KV-cache MB | KV compression | Cosine sim | Top-1 token | Decode tok/s |
|---|---|---|---|---|---|
| FP16 baseline | 144.0 | 1.0× | 1.0000 | Paris | 77.6 |
| PolarQuant 3-bit | 31.5 | **4.6×** | 0.9925 | Paris | 31.9 |

### Qwen3.5-9B-MLX-4bit · mixed attention+SSM · KV-only layers only

| Method | Total cache MB | KV-only cache MB | KV compression | Decode tok/s |
|---|---|---|---|---|
| FP16 baseline | 34.73 | 8.39 | 1.0× | 44.4 |
| PolarQuant 3-bit | 49.65 | 0.26 | **32.3×** | 32.0 |

## What you can compare

- **No KV cache**: recompute attention over the full growing prompt each decode step
- **FP16 KV cache**: standard incremental decoding
- **Compressed KV cache (PolarQuant-only)**: stores quantized keys/values, dequantizes on fetch

## Install (macOS)

### Option 1: venv + pip (recommended)

```bash
cd turboquant-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install "mlx>=0.22.0" "mlx-lm>=0.22.0" "numpy>=1.24.0"
```

### Option 2: uv (if you have it installed)

```bash
cd turboquant-lab
uv sync --dev
```

Notes:

- First run with `mlx-community/Qwen3.5-9B-MLX-4bit` will download ~6 GB of weights; `Qwen3-4B-Instruct-2507-4bit` is ~2.5 GB.
- `Qwen3.5-9B-MLX-4bit` mixes full-attention and linear-attention / SSM layers. `polar` mode preserves that structure and replaces only `KVCache` entries with `PolarQuantKVCache`.
- `Qwen3-4B-Instruct-2507-4bit` is a standard full-attention transformer; every layer gets a `PolarQuantKVCache` so compression ratios are clean (~4.6× at seq 1024).

## Usage

### Drop-in cache usage with `mlx-lm`

```python
from mlx_lm import load

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache

model, tokenizer = load("mlx-community/Qwen3.5-9B-MLX-4bit")
head_dim = infer_head_dim(model)

# fp16 cache
cache = make_cache(model, "fp16", head_dim=head_dim)

# compressed cache
cache = make_cache(model, "polar", head_dim=head_dim, bits=3)
```

## Local RAG Q&A demo

Put `.txt` files under `docs/sample/`, then run:

```bash
uv run python scripts/rag_qa.py --docs docs/sample --model mlx-community/Qwen3.5-9B-MLX-4bit --cache fp16
uv run python scripts/rag_qa.py --docs docs/sample --model mlx-community/Qwen3.5-9B-MLX-4bit --cache polar --bits 3
```

## Benchmarks

```bash
uv run python benchmarks/bench_quality.py
uv run python benchmarks/bench_memory_speed.py
uv run python benchmarks/bench_full.py
```

Run both models together:

```bash
uv run python benchmarks/bench_full.py  # defaults: Qwen3.5-9B + Qwen3-4B-Instruct-2507
uv run python benchmarks/bench_full.py --models mlx-community/Qwen3-4B-Instruct-2507-4bit --bits 4
```

All benchmark scripts support:

- `--model` (default: `mlx-community/Qwen3.5-9B-MLX-4bit`)
- `--models` list (bench_full.py: space-separated, defaults to both models above)
- `--bits` for PolarQuant (default: `3`)

## Tests

```bash
uv run pytest -q
```

## How it works

```
keys / values (FP16)
     │
     ▼
 normalize → random orthogonal rotation (fixed per session)
     │
     ▼
 Lloyd-Max scalar quantize per coordinate → uint8 indices + FP16 norms
     │
     ▼
 bit-pack indices into uint32  ← actual memory saving
     │  (stored: indices + norms)
     ▼
 unpack → centroid lookup → inverse-rotate → rescale   (on each decode step)
     │
     ▼
 FP16 keys/values → standard attention
```

`PolarQuantCompressor` owns the compress / dequantize logic.
`PolarQuantKVCache` owns storage and the `mlx-lm` interface.
`integration.make_polar_cache` is the one-line user API.

## Why is decode slower at short contexts?

PolarQuantKVCache **dequantizes the full cache on every decode step**
(unpack → centroid lookup → inverse-rotate).
At short sequences (< ~2 K tokens) that overhead outweighs the bandwidth
saving from the smaller compressed store.

The speed crossover happens when attention is **memory-bandwidth-bound** —
typically at context lengths > 4 K tokens — where fetching 4–5× fewer bytes
from DRAM is faster than paying the dequantize cost.

A future QJL-based SDPA patch would attend directly in compressed space
and eliminate the dequantize step, making decode faster even at medium contexts.

## Architecture

```
kv_cache_rag_lab/
├── cache/
│   ├── compressor.py       # PolarQuantCompressor  (compress / dequantize logic)
│   ├── polar_cache.py      # PolarQuantKVCache     (storage + mlx-lm interface)
│   └── polar_quant.py      # PolarQuant            (rotation + Lloyd-Max quant)
├── integration.py          # make_polar_cache()    (user-facing entry point)
├── codebooks.py            # Lloyd-Max codebook generation + loading
├── packing.py              # bit-pack / unpack uint32 helpers
├── rag/
│   └── simple_rag.py       # tiny TF-IDF retrieval
└── mlx_utils.py            # shared head-dim / cache-creation helpers

benchmarks/
├── bench_quality.py
├── bench_memory_speed.py
└── bench_full.py

scripts/
└── rag_qa.py

tests/
├── test_cache_interface.py
└── test_make_cache_qwen.py
```

## Contributing

See `CONTRIBUTING.md`.
