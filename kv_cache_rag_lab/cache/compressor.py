"""
PolarQuantCompressor: PolarQuant-based KV cache compressor.

Separates compression logic from cache storage, making the quantize /
dequantize path explicit and easy to swap.

Keys and values use independent rotation matrices (different seeds)
so their quantization errors are uncorrelated.
"""

from dataclasses import dataclass

import mlx.core as mx

from .polar_quant import PolarQuant


@dataclass
class CompressedKeys:
    """Compressed key cache storage."""
    indices: mx.array  # (..., dim) uint8 — codebook indices per coordinate
    norms: mx.array    # (..., 1)   float — original vector norms


@dataclass
class CompressedValues:
    """Compressed value cache storage."""
    indices: mx.array  # (..., dim) uint8 — codebook indices per coordinate
    norms: mx.array    # (..., 1)   float — original vector norms


class PolarQuantCompressor:
    """PolarQuant compressor for KV cache.

    Provides compress_keys, compress_values, attention_scores, and
    reconstruct_values using PolarQuant (rotation + Lloyd-Max scalar
    quantization).  No QJL residual correction.

    Args:
        bits: Bits per coordinate (2, 3, or 4).
        dim: Head dimension.
        key_seed: RNG seed for the key rotation matrix.
        value_seed: RNG seed for the value rotation matrix.
    """

    def __init__(
        self,
        bits: int,
        dim: int,
        key_seed: int = 42,
        value_seed: int = 43,
    ):
        self.bits = int(bits)
        self.dim = int(dim)
        self.key_pq = PolarQuant(bits=self.bits, dim=dim, seed=key_seed)
        self.value_pq = PolarQuant(bits=self.bits, dim=dim, seed=value_seed)

    def compress_keys(self, keys: mx.array) -> CompressedKeys:
        """Rotate, normalize, and quantize key vectors."""
        _, indices, norms = self.key_pq.quantize_and_reconstruct(keys)
        return CompressedKeys(indices=indices, norms=norms)

    def compress_values(self, values: mx.array) -> CompressedValues:
        """Rotate, normalize, and quantize value vectors."""
        indices, norms = self.value_pq.quantize(values)
        return CompressedValues(indices=indices, norms=norms)

    def attention_scores(
        self,
        queries: mx.array,
        compressed_keys: CompressedKeys,
        scale: float,
    ) -> mx.array:
        """Compute attention scores using dequantized keys.

        Dequantizes the compressed keys (unpack → centroid lookup →
        inverse-rotate → rescale by norm) then computes scaled dot-product
        with queries.  QJL residual correction is not implemented.
        """
        queries_scaled = queries * scale
        reconstructed_keys = self.key_pq.dequantize(
            compressed_keys.indices, compressed_keys.norms
        )
        return queries_scaled @ mx.swapaxes(reconstructed_keys, -2, -1)

    def reconstruct_values(self, compressed_values: CompressedValues) -> mx.array:
        """Dequantize compressed value vectors."""
        return self.value_pq.dequantize(
            compressed_values.indices, compressed_values.norms
        )
