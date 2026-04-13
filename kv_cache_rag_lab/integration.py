"""
Integration with mlx-lm generate pipeline.

Key function: make_polar_cache(model, bits, head_dim)
  Creates one PolarQuantKVCache per attention layer and returns the full
  per-layer cache list compatible with mlx-lm's generate() call.

Speed note
----------
PolarQuant dequantizes the full KV cache on every update_and_fetch call.
This means decode is slightly *slower* than FP16 at short contexts because
the rotate→quantize→unpack→dequantize round-trip adds compute on top of
attention.

The speed crossover happens when the KV cache is **memory-bandwidth-bound**,
i.e., at long contexts (typically > 4 K tokens) where fetching 4–5× fewer
bytes from DRAM outweighs the quantization overhead.

A future optimisation (QJL) would patch scaled_dot_product_attention to
attend directly in compressed space and eliminate the dequantize step.
"""

import mlx.nn as nn

from .cache.polar_cache import PolarQuantKVCache
from .mlx_utils import infer_head_dim, _infer_n_layers


def make_polar_cache(
    model: nn.Module,
    bits: int = 3,
    head_dim: int | None = None,
) -> list:
    """Create PolarQuantKVCache instances for each layer.

    For mixed-architecture models (e.g. Qwen3.5 with SSM / linear-attention
    layers), only full-attention KVCache slots are replaced — other cache types
    are preserved as returned by model.make_cache().

    Args:
        model: mlx-lm loaded model.
        bits: PolarQuant bits per coordinate (2, 3, or 4).
        head_dim: Head dimension.  Auto-detected from model.args when None.

    Returns:
        Per-layer cache list compatible with mlx-lm generate().
    """
    from mlx_lm.models import cache as mlx_cache

    if head_dim is None:
        head_dim = infer_head_dim(model)

    if hasattr(model, "make_cache"):
        base = model.make_cache()
        return [
            PolarQuantKVCache(bits=bits, head_dim=head_dim)
            if isinstance(c, mlx_cache.KVCache)
            else c
            for c in base
        ]
    else:
        n_layers = _infer_n_layers(model)
        return [
            PolarQuantKVCache(bits=bits, head_dim=head_dim)
            for _ in range(n_layers)
        ]
