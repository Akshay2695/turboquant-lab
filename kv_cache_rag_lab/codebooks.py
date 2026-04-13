import os
from functools import lru_cache

import numpy as np
import mlx.core as mx


_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_CODEBOOK_PATH = os.path.join(_DATA_DIR, "codebooks.npz")


def _ensure_codebooks(bits_list=(1, 2, 3, 4), *, sigma: float = 1.0, k: float = 5.0, n_samples: int = 2_000_000, max_iter: int = 50):
    os.makedirs(_DATA_DIR, exist_ok=True)
    if os.path.exists(_CODEBOOK_PATH):
        return

    rng = np.random.RandomState(0)
    xs = (rng.randn(n_samples).astype(np.float32) * sigma)

    results: dict[str, np.ndarray] = {}

    support_min = -k * sigma
    support_max = k * sigma

    for bits in bits_list:
        n_levels = 2**bits

        centroids = np.linspace(support_min, support_max, n_levels + 2, dtype=np.float32)[1:-1]

        for _ in range(max_iter):
            boundaries = np.empty(n_levels + 1, dtype=np.float32)
            boundaries[0] = support_min
            boundaries[-1] = support_max
            boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

            clipped = np.clip(xs, support_min, support_max)
            idx = np.searchsorted(boundaries[1:-1], clipped, side="right")

            new_centroids = centroids.copy()
            for i in range(n_levels):
                mask = idx == i
                if mask.any():
                    new_centroids[i] = float(clipped[mask].mean())

            if float(np.max(np.abs(new_centroids - centroids))) < 1e-6:
                centroids = new_centroids
                break
            centroids = new_centroids

        boundaries = np.empty(n_levels + 1, dtype=np.float32)
        boundaries[0] = support_min
        boundaries[-1] = support_max
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        results[f"bits{bits}_centroids"] = centroids.astype(np.float32)
        results[f"bits{bits}_boundaries"] = boundaries.astype(np.float32)

    np.savez_compressed(_CODEBOOK_PATH, **results)


def _load_raw_codebook(bits: int) -> tuple[np.ndarray, np.ndarray]:
    _ensure_codebooks()
    data = np.load(_CODEBOOK_PATH)
    return data[f"bits{bits}_centroids"], data[f"bits{bits}_boundaries"]


@lru_cache(maxsize=32)
def load_codebook(bits: int, dim: int) -> tuple[mx.array, mx.array]:
    raw_centroids, raw_boundaries = _load_raw_codebook(bits)
    scale = 1.0 / np.sqrt(dim)
    centroids = mx.array((raw_centroids * scale).astype(np.float32))
    boundaries = mx.array((raw_boundaries * scale).astype(np.float32))
    return centroids, boundaries
