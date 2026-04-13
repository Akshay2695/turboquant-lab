import mlx.core as mx
from mlx_lm.models import cache as mlx_cache

from .cache import PolarQuantKVCache


def infer_head_dim(model) -> int:
    args = model.args
    head_dim = getattr(args, "head_dim", None)
    if head_dim is not None:
        return head_dim

    text_config = getattr(args, "text_config", None)
    if isinstance(text_config, dict):
        head_dim = text_config.get("head_dim")
        if head_dim is not None:
            return head_dim
        hidden_size = text_config.get("hidden_size")
        n_heads = text_config.get("num_attention_heads")
        if hidden_size is not None and n_heads is not None:
            return hidden_size // n_heads

    hidden_size = getattr(args, "hidden_size", None)
    n_heads = getattr(args, "num_attention_heads", None)
    if hidden_size is not None and n_heads is not None:
        return hidden_size // n_heads

    raise ValueError("Could not infer head_dim from model.args")


def _infer_n_layers(model) -> int:
    args = model.args
    for attr in ("num_hidden_layers", "n_layers", "num_layers"):
        v = getattr(args, attr, None)
        if v is not None:
            return int(v)
        if isinstance(getattr(args, "text_config", None), dict):
            v = args.text_config.get(attr)
            if v is not None:
                return int(v)
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is not None:
        return len(layers)
    raise ValueError("Could not infer number of layers from model")


def make_cache(model, mode: str, *, bits: int = 3, head_dim: int | None = None):
    if mode == "none":
        return None

    if head_dim is None:
        head_dim = infer_head_dim(model)

    if hasattr(model, "make_cache"):
        base = model.make_cache()
    else:
        n_layers = _infer_n_layers(model)
        base = [mlx_cache.KVCache() for _ in range(n_layers)]

    if mode == "fp16":
        return base

    if mode == "polar":
        from .integration import make_polar_cache
        return make_polar_cache(model, bits=bits, head_dim=head_dim)

    raise ValueError(f"Unknown cache mode: {mode}")


def cache_nbytes(cache) -> int:
    if cache is None:
        return 0
    total = 0
    for c in cache:
        total += int(getattr(c, "nbytes", 0))
    return total


def cache_kv_nbytes(cache) -> int:
    if cache is None:
        return 0
    total = 0
    for c in cache:
        if isinstance(c, (mlx_cache.KVCache, PolarQuantKVCache)):
            total += int(getattr(c, "nbytes", 0))
    return total


def eval_cache(cache):
    if cache is None:
        return
    for c in cache:
        keys = getattr(c, "keys", None)
        values = getattr(c, "values", None)
        if keys is not None:
            mx.eval(keys)
        if values is not None:
            mx.eval(values)
