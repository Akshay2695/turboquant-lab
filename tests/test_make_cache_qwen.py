from mlx_lm import load

from kv_cache_rag_lab.mlx_utils import infer_head_dim, make_cache


def test_qwen_make_cache_structure():
    model, _ = load("mlx-community/Qwen3.5-9B-MLX-4bit")

    head_dim = infer_head_dim(model)
    assert isinstance(head_dim, int)
    assert head_dim > 0

    fp16 = make_cache(model, "fp16", head_dim=head_dim)
    polar = make_cache(model, "polar", head_dim=head_dim, bits=3)

    assert isinstance(fp16, list)
    assert isinstance(polar, list)
    assert len(fp16) == len(polar) == len(model.layers)
