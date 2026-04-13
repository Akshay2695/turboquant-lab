import mlx.core as mx


def pack_indices(indices: mx.array, bits: int) -> mx.array:
    shape = indices.shape
    dim = shape[-1]
    vals_per_int = 32 // bits
    n_packed = (dim + vals_per_int - 1) // vals_per_int

    pad_size = n_packed * vals_per_int - dim
    if pad_size > 0:
        pad_shape = (*shape[:-1], pad_size)
        indices = mx.concatenate([indices, mx.zeros(pad_shape, dtype=indices.dtype)], axis=-1)

    reshaped = indices.reshape(*shape[:-1], n_packed, vals_per_int).astype(mx.uint32)
    shifts = mx.arange(vals_per_int).astype(mx.uint32) * bits
    shifted = reshaped << shifts

    packed = shifted[..., 0]
    for i in range(1, vals_per_int):
        packed = packed | shifted[..., i]

    return packed


def unpack_indices(packed: mx.array, bits: int, dim: int) -> mx.array:
    shape = packed.shape
    vals_per_int = 32 // bits
    mask = mx.array((1 << bits) - 1, dtype=mx.uint32)

    expanded = mx.expand_dims(packed, axis=-1)
    shifts = mx.arange(vals_per_int).astype(mx.uint32) * bits
    extracted = (expanded >> shifts) & mask

    full_dim = shape[-1] * vals_per_int
    flat = extracted.reshape(*shape[:-1], full_dim)
    return flat[..., :dim].astype(mx.uint8)
