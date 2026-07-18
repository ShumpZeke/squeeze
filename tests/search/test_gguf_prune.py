import pytest

from squeeze.search.gguf_prune import remap_pruned_tensor_name


def test_pruned_tensor_name_removes_target_and_renumbers_later_blocks() -> None:
    assert remap_pruned_tensor_name("token_embd.weight", dropped_block=3) == "token_embd.weight"
    assert remap_pruned_tensor_name("blk.2.attn_qkv.weight", dropped_block=3) == "blk.2.attn_qkv.weight"
    assert remap_pruned_tensor_name("blk.3.attn_qkv.weight", dropped_block=3) is None
    assert remap_pruned_tensor_name("blk.4.attn_qkv.weight", dropped_block=3) == "blk.3.attn_qkv.weight"
    assert remap_pruned_tensor_name("blk.11.ffn_down.weight", dropped_block=3) == "blk.10.ffn_down.weight"


def test_pruned_tensor_name_rejects_negative_drop_index() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        from pathlib import Path

        from squeeze.search.gguf_prune import write_pruned_fp16_gguf

        write_pruned_fp16_gguf(Path("missing.gguf"), Path("out.gguf"), dropped_block=-1)
