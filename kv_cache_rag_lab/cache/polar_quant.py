import numpy as np
import mlx.core as mx

from kv_cache_rag_lab.codebooks import load_codebook


class PolarQuant:
    def __init__(self, *, bits: int, dim: int, seed: int = 42):
        self.bits = int(bits)
        self.dim = int(dim)
        self.levels = 2**self.bits
        self.seed = int(seed)

        self.rotation = self._generate_rotation_matrix(self.dim, self.seed)
        self.rotation_t = self.rotation.T

        self.centroids, self.boundaries = load_codebook(self.bits, self.dim)

    def quantize(self, vectors: mx.array) -> tuple[mx.array, mx.array]:
        norms = mx.linalg.norm(vectors, axis=-1, keepdims=True)
        unit = vectors / mx.maximum(norms, 1e-8)
        rotated = unit @ self.rotation_t

        inner_bounds = self.boundaries[1:-1]
        indices = mx.zeros(rotated.shape, dtype=mx.uint8)
        for i in range(self.levels - 1):
            indices = indices + (rotated > inner_bounds[i]).astype(mx.uint8)

        return indices, norms

    def dequantize(self, indices: mx.array, norms: mx.array) -> mx.array:
        rotated_recon = self.centroids[indices]
        unit_recon = rotated_recon @ self.rotation
        return unit_recon * norms

    def quantize_and_reconstruct(
        self, vectors: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        indices, norms = self.quantize(vectors)
        reconstructed = self.dequantize(indices, norms)
        return reconstructed, indices, norms

    @staticmethod
    def _generate_rotation_matrix(dim: int, seed: int) -> mx.array:
        rng = np.random.RandomState(seed)
        gaussian = rng.randn(dim, dim).astype(np.float32)
        q, r = np.linalg.qr(gaussian)
        d = np.diag(r)
        ph = np.sign(d)
        q *= ph[np.newaxis, :]
        return mx.array(q)
