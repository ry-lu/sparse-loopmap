"""The LoopMap patch (``sparse_loopmap/loopmap_patch.py``) on a small random
LoopMap aggregator: 64 views of 69 tokens, 128 channels, two 64-dimensional
heads, run under bf16 autocast in query chunks of 1000 tokens.

Summary of tests in this file:
- test_chunked_block_is_bitwise_identical: at a 0.01 budget, a sparse global
  block run in 1000-token query chunks gives bitwise the same tokens as one
  chunk of all tokens, with 1, CHUNKS_PER_ATTEND and 16 chunks per attend call.
- test_full_budget_block_matches_upstream: at a budget of 1.0, the sparse global
  block's update (output minus input) is within relative error TOLERANCE of the
  update of LoopMap's unpatched global block.
- test_fused_frame_block_matches_upstream: the fused frame block's update is
  within relative error TOLERANCE of the update of LoopMap's unpatched frame
  block.
- test_install_then_uninstall_restores_dense: install() gives a model without a
  memory-efficient schedule a MemoryEfficientInference; the aggregator's output
  then differs from the dense output and is finite, and after uninstall() it
  equals the dense output bitwise.

Every test is marked `cuda` and skipped without CUDA; the file is skipped
without the loopmap package.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

pytest.importorskip("loopmap")
from loopmap.models.layers.aggregator import Aggregator  # noqa: E402
from loopmap.models.memory_efficient_inference import (  # noqa: E402
    MemoryEfficientInference,
    aggregate_tokens_memory_efficient,
)

from sparse_loopmap import install, loopmap_patch, uninstall  # noqa: E402

DEVICE = "cuda"  # the Triton kernels run on CUDA
# 64-dimensional heads, as in LoopMap
EMBED_DIM, NUM_HEADS, NUM_REGISTERS = 128, 2, 4
GRID = (8, 8)  # patch rows and columns per view
VIEWS = 64  # 64 views of 69 tokens, several query chunks of CHUNK_TOKENS
CHUNK_TOKENS = 1000  # small query chunks, so every block runs several
# bf16 rounding of attention inputs, relative to the size of the block's update
TOLERANCE = 2e-2


def skip_without_cuda() -> None:
    """Skip the calling test when no CUDA GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("the Triton kernels need a CUDA GPU")


def make_aggregator() -> nn.Module:
    """A two-layer LoopMap aggregator with random weights whose residual
    branches matter."""
    torch.manual_seed(0)
    aggregator = (
        Aggregator(
            EMBED_DIM,
            depth=2,
            num_heads=NUM_HEADS,
            num_register_tokens=NUM_REGISTERS,
            register_attention_block_indices=(),
            cached_layer_indices=(1,),
        )
        .to(DEVICE)
        .eval()
    )
    with torch.no_grad():
        for name, parameter in aggregator.named_parameters():
            if name.endswith("gamma"):
                parameter.fill_(1.0)
        for name, buffer in aggregator.named_buffers():
            if name.endswith("bias_mask"):
                # LoopMap masks the key bias only
                buffer[EMBED_DIM : 2 * EMBED_DIM] = 0.0
                buffer[:EMBED_DIM] = buffer[2 * EMBED_DIM :] = 1.0
    return aggregator


def make_tokens() -> tuple[torch.Tensor, int]:
    """Residual stream [N, C] fp32 of VIEWS views."""
    tokens_per_view = 1 + NUM_REGISTERS + GRID[0] * GRID[1]
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    return torch.randn(
        VIEWS * tokens_per_view, EMBED_DIM, device=DEVICE, generator=generator
    ), tokens_per_view


def run_in_autocast(function: Callable[..., Any], *arguments: Any) -> Any:
    """Call function under LoopMap's bf16 autocast without gradients."""
    with (
        torch.no_grad(),
        torch.autocast(DEVICE, dtype=torch.bfloat16, cache_enabled=False),
    ):
        return function(*arguments)


def update_error(
    updated: torch.Tensor, reference: torch.Tensor, original: torch.Tensor
) -> float:
    """Relative error of a block's update (output minus input) against the
    reference update."""
    return float((updated - reference).norm() / (reference - original).norm())


def make_sparse_layer(budget: float) -> loopmap_patch.SparseLayer:
    """Settings of global layer 0 at a budget fraction."""
    return loopmap_patch.SparseLayer(
        0, loopmap_patch.PERCENT_PER_FRACTION * budget, 1 + NUM_REGISTERS
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "chunks_per_attend", [1, loopmap_patch.CHUNKS_PER_ATTEND, 16]
)
def test_chunked_block_is_bitwise_identical(
    monkeypatch: pytest.MonkeyPatch, chunks_per_attend: int
) -> None:
    """A sparse global block gives bitwise the same tokens with small query
    chunks as with one chunk."""
    skip_without_cuda()
    monkeypatch.setattr(loopmap_patch, "CHUNKS_PER_ATTEND", chunks_per_attend)
    block = make_aggregator().inter_frame_blocks[0]
    tokens, tokens_per_view = make_tokens()
    whole, chunked = tokens.clone(), tokens.clone()
    run_in_autocast(
        loopmap_patch.run_sparse_global_block,
        block,
        whole,
        len(tokens),
        tokens_per_view,
        make_sparse_layer(0.01),
    )
    run_in_autocast(
        loopmap_patch.run_sparse_global_block,
        block,
        chunked,
        CHUNK_TOKENS,
        tokens_per_view,
        make_sparse_layer(0.01),
    )
    assert torch.equal(whole, chunked)


@pytest.mark.cuda
def test_full_budget_block_matches_upstream() -> None:
    """At a budget of all keys the sparse global block is LoopMap's dense block
    up to bf16 rounding."""
    skip_without_cuda()
    block = make_aggregator().inter_frame_blocks[0]
    tokens, tokens_per_view = make_tokens()
    sparse, dense = tokens.clone(), tokens.clone()
    run_in_autocast(
        loopmap_patch.run_sparse_global_block,
        block,
        sparse,
        CHUNK_TOKENS,
        tokens_per_view,
        make_sparse_layer(1.0),
    )
    run_in_autocast(
        loopmap_patch.UPSTREAM_GLOBAL_BLOCK, block, dense[None], CHUNK_TOKENS
    )
    assert update_error(sparse, dense, tokens) < TOLERANCE


@pytest.mark.cuda
def test_fused_frame_block_matches_upstream() -> None:
    """The fused frame block is LoopMap's frame block up to bf16 rounding."""
    skip_without_cuda()
    aggregator = make_aggregator()
    tokens, tokens_per_view = make_tokens()
    rope = aggregator.patch_rope(GRID, torch.device(DEVICE))
    fused, upstream = (
        tokens.clone().view(VIEWS, tokens_per_view, EMBED_DIM) for _ in range(2)
    )
    frames_per_chunk = CHUNK_TOKENS // tokens_per_view
    run_in_autocast(
        loopmap_patch.run_fused_frame_block,
        aggregator.frame_blocks[0],
        fused,
        rope,
        frames_per_chunk,
    )
    run_in_autocast(
        loopmap_patch.UPSTREAM_FRAME_BLOCK,
        aggregator.frame_blocks[0],
        upstream,
        rope,
        frames_per_chunk,
    )
    assert (
        update_error(fused.view_as(tokens), upstream.view_as(tokens), tokens)
        < TOLERANCE
    )


@pytest.mark.cuda
def test_install_then_uninstall_restores_dense() -> None:
    """install() changes the aggregator's output and uninstall() brings back
    LoopMap's dense output bitwise."""
    skip_without_cuda()
    aggregator = make_aggregator()
    model = SimpleNamespace(
        aggregator=aggregator, memory_efficient_inference=None
    )
    tokens, tokens_per_view = make_tokens()
    rope = aggregator.patch_rope(GRID, torch.device(DEVICE))

    def run_aggregator() -> torch.Tensor:
        stream = tokens.clone().view(1, VIEWS, tokens_per_view, EMBED_DIM)
        config = MemoryEfficientInference()
        run_in_autocast(
            aggregate_tokens_memory_efficient,
            aggregator,
            stream,
            rope,
            config,
            "none",
            DEVICE,
        )
        return stream

    dense = run_aggregator()
    install(model, 0.01)
    assert isinstance(
        model.memory_efficient_inference, MemoryEfficientInference
    )
    sparse = run_aggregator()
    uninstall(model)
    restored = run_aggregator()
    assert not torch.equal(sparse, dense) and bool(torch.isfinite(sparse).all())
    assert torch.equal(restored, dense)
