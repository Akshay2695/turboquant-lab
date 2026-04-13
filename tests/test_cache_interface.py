import mlx.core as mx

from kv_cache_rag_lab.cache import PolarQuantKVCache


def test_polar_cache_update_and_fetch_shapes():
    cache = PolarQuantKVCache(bits=3, head_dim=8)

    keys = mx.zeros((1, 2, 3, 8), dtype=mx.float16)
    values = mx.zeros((1, 2, 3, 8), dtype=mx.float16)

    k, v = cache.update_and_fetch(keys, values)
    assert k.shape == (1, 2, 3, 8)
    assert v.shape == (1, 2, 3, 8)
    assert cache.size() == 3
    assert cache.nbytes > 0


def test_polar_cache_trim():
    cache = PolarQuantKVCache(bits=3, head_dim=8)
    keys = mx.zeros((1, 1, 5, 8), dtype=mx.float16)
    values = mx.zeros((1, 1, 5, 8), dtype=mx.float16)
    cache.update_and_fetch(keys, values)

    trimmed = cache.trim(2)
    assert trimmed == 2
    assert cache.size() == 3
