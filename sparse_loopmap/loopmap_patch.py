"""install(model, budget): the global attention layers of a LoopMap model
become sparse, patched in at runtime."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as functional
from loopmap.models import memory_efficient_inference
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from loopmap.models.sequence_parallel_inference import (
    SequenceParallelInference,
)
from torch import nn

from . import kernels
from .fused import finish_block, layer_norm_to_bf16, normalize_heads

# fraction of the keys each query attends to, where poses match dense
DEFAULT_BUDGET = 0.01
# global layer l samples with seed SEED + l, so runs are reproducible
SEED = 31
PERCENT_PER_FRACTION = 100  # the kernels take the budget in percent
# fewest sampled keys per query, so short sequences keep enough keys
MIN_KEYS = 1000
# the camera token, first in each view, is attended exactly and the rest sampled
NUM_EXACT_PER_VIEW = 1
NUM_PROJECTIONS = 3  # the qkv projection holds queries, keys and values
# attend spans two memory chunks: fuller query tiles, peak within 1 GiB of dense
CHUNKS_PER_ATTEND = 2
# attribute of a patched global block holding its SparseLayer
SPARSE_LAYER_ATTRIBUTE = "sparse_layer"
# attribute marking a patched frame block
FUSED_FRAME_ATTRIBUTE = "is_fused_frame_block"
# LoopMap's global block, unpatched
UPSTREAM_GLOBAL_BLOCK = memory_efficient_inference.run_global_block_chunked
# LoopMap's frame block, unpatched
UPSTREAM_FRAME_BLOCK = memory_efficient_inference.run_frame_block_chunked


@dataclass(frozen=True)
class SparseLayer:
    """What a global block needs to attend sparsely: its layer index and the
    budget."""

    layer: int
    budget_percent: float


@lru_cache(maxsize=16)
def order_keys(
    num_tokens: int,
    tokens_per_view: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Position of every token among keys ordered candidates first, camera
    tokens last; and the candidate count."""
    token_ids = torch.arange(num_tokens, device=device)
    is_exact = (token_ids % tokens_per_view) < NUM_EXACT_PER_VIEW
    order = torch.cat([token_ids[~is_exact], token_ids[is_exact]])
    position = torch.empty(num_tokens, device=device, dtype=torch.int32)
    position[order] = torch.arange(num_tokens, device=device, dtype=torch.int32)
    return position, int((~is_exact).sum())


def compute_head_strides(
    num_tokens: int, head_dim: int
) -> tuple[int, int, int]:
    """(frame, head, row) strides of a [heads, tokens, head_dim] tensor."""
    return 0, num_tokens * head_dim, head_dim


def project_all_heads(
    block: nn.Module,
    tokens: torch.Tensor,
    chunks: list[slice],
    key_position: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Queries [H, N, D] in token order and keys, values [H, N, D] ordered
    candidates first, a chunk at a time."""
    num_tokens, channels = tokens.shape
    num_heads = block.attn.num_heads
    shape = (num_heads, num_tokens, channels // num_heads)
    outputs = tuple(
        torch.empty(shape, device=tokens.device, dtype=torch.bfloat16)
        for _ in range(NUM_PROJECTIONS)
    )
    for chunk in chunks:
        projection = block.attn.qkv(
            layer_norm_to_bf16(tokens[chunk], block.norm1)
        )
        normalize_heads(
            projection,
            block.attn,
            outputs,
            compute_head_strides(num_tokens, shape[-1]),
            key_position=key_position,
            first_row=chunk.start,
        )
    return outputs


def compute_masked_qkv_bias(linear: nn.Linear) -> torch.Tensor | None:
    """The qkv bias as LoopMap's LinearKMaskedBias applies it: scaled by its
    bias mask."""
    mask = getattr(linear, "bias_mask", None)
    return (
        linear.bias
        if mask is None
        else linear.bias * mask.to(linear.bias.dtype)
    )


def project_queries(block: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Queries [H, M, D] of tokens [M, C] from the query columns of the qkv
    projection."""
    num_tokens, channels = tokens.shape
    num_heads = block.attn.num_heads
    bias = compute_masked_qkv_bias(block.attn.qkv)
    projection = functional.linear(
        layer_norm_to_bf16(tokens, block.norm1),
        block.attn.qkv.weight[:channels],
        None if bias is None else bias[:channels],
    )
    queries = torch.empty(
        num_heads,
        num_tokens,
        channels // num_heads,
        device=tokens.device,
        dtype=torch.bfloat16,
    )
    normalize_heads(
        projection,
        block.attn,
        (queries,),
        compute_head_strides(num_tokens, channels // num_heads),
    )
    return queries


def run_sparse_global_block(
    block: nn.Module,
    tokens: torch.Tensor,
    chunk_tokens: int,
    tokens_per_view: int,
    sparse_layer: SparseLayer,
) -> None:
    """A global block in place on tokens [N, C] fp32: plan over all queries,
    then attend and finish chunk by chunk."""
    num_tokens = tokens.shape[0]
    key_position, num_candidates = order_keys(
        num_tokens, tokens_per_view, tokens.device
    )
    chunks = [
        slice(start, min(start + chunk_tokens, num_tokens))
        for start in range(0, num_tokens, chunk_tokens)
    ]
    queries, keys, values = project_all_heads(
        block, tokens, chunks, key_position
    )
    generator = torch.Generator(device=tokens.device).manual_seed(
        SEED + sparse_layer.layer
    )
    # K = budget * N over all tokens, at least MIN_KEYS, at most all candidates
    num_keys = max(
        sparse_layer.budget_percent / PERCENT_PER_FRACTION * num_tokens,
        MIN_KEYS,
    )
    budget_percent = PERCENT_PER_FRACTION * min(1.0, num_keys / num_candidates)
    plan = kernels.make_plan(
        queries, keys, values, budget_percent, num_candidates, generator
    )
    # attend re-projects its queries, so they never coexist with MLP activations
    del queries
    attend_tokens = chunk_tokens * CHUNKS_PER_ATTEND
    for attend_start in range(0, num_tokens, attend_tokens):
        attend_stop = min(attend_start + attend_tokens, num_tokens)
        attended = kernels.attend(
            project_queries(block, tokens[attend_start:attend_stop]),
            keys,
            values,
            plan,
            attend_start,
            num_candidates,
            num_tokens,
        ).flatten(1)
        first_chunk = attend_start // chunk_tokens
        stop_chunk = (attend_stop + chunk_tokens - 1) // chunk_tokens
        for chunk in chunks[first_chunk:stop_chunk]:
            finish_block(
                block,
                tokens[chunk],
                attended[
                    chunk.start - attend_start : chunk.stop - attend_start
                ],
            )


def run_global_block(
    block: nn.Module,
    tokens: torch.Tensor,
    chunk_tokens: int,
    sequence_parallel: SequenceParallelInference | None = None,
    tokens_per_frame: int | None = None,
) -> None:
    """LoopMap's run_global_block_chunked, sparse for the blocks install()
    patched."""
    sparse_layer = getattr(block, SPARSE_LAYER_ATTRIBUTE, None)
    if sparse_layer is None:
        return UPSTREAM_GLOBAL_BLOCK(
            block, tokens, chunk_tokens, sequence_parallel, tokens_per_frame
        )
    if (
        sequence_parallel is not None
        or tokens.shape[0] != 1
        or tokens_per_frame is None
    ):
        raise NotImplementedError(
            "sparse attention runs one scene on one GPU, "
            "called by LoopMap's schedule"
        )
    return run_sparse_global_block(
        block, tokens[0], chunk_tokens, tokens_per_frame, sparse_layer
    )


def run_fused_frame_block(
    block: nn.Module,
    frame_tokens: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    frames_per_chunk: int,
) -> None:
    """A frame block in place on (frames, T, C) fp32 tokens with the fused
    kernels, a chunk of frames at a time. q, k, v are stored token-major, so
    the attention output is already [tokens, C] without a transpose copy."""
    num_frames, tokens_per_frame, channels = frame_tokens.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    strides = (tokens_per_frame * channels, head_dim, channels)
    for start in range(0, num_frames, frames_per_chunk):
        tokens = frame_tokens[start : start + frames_per_chunk].view(
            -1, channels
        )
        projection = block.attn.qkv(layer_norm_to_bf16(tokens, block.norm1))
        shape = (
            tokens.shape[0] // tokens_per_frame,
            tokens_per_frame,
            num_heads,
            head_dim,
        )
        q, k, v = (
            torch.empty(shape, device=tokens.device, dtype=projection.dtype)
            for _ in range(NUM_PROJECTIONS)
        )
        normalize_heads(
            projection, block.attn, (q, k, v), strides, tokens_per_frame, rope
        )
        attended = (
            functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            .transpose(1, 2)
            .reshape(-1, channels)
        )
        finish_block(block, tokens, attended)


def run_frame_block(
    block: nn.Module,
    frame_tokens: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    frames_per_chunk: int,
) -> None:
    """LoopMap's run_frame_block_chunked, fused for the blocks install()
    patched."""
    if not getattr(block, FUSED_FRAME_ATTRIBUTE, False):
        return UPSTREAM_FRAME_BLOCK(block, frame_tokens, rope, frames_per_chunk)
    return run_fused_frame_block(block, frame_tokens, rope, frames_per_chunk)


def find_global_blocks(aggregator: nn.Module) -> list[nn.Module]:
    """The global attention blocks of a LoopMap aggregator, in layer order."""
    kinds = aggregator.inter_frame_attention_types
    return [
        block
        for block, kind in zip(
            aggregator.inter_frame_blocks, kinds, strict=False
        )
        if kind == "global"
    ]


def install(model: nn.Module, budget: float = DEFAULT_BUDGET) -> nn.Module:
    """Give a LoopMap model sparse global attention at the key budget, a
    fraction of the tokens per query."""
    if not 0 < budget <= 1:
        raise ValueError(f"budget must be in (0, 1], got {budget}")
    aggregator = model.aggregator
    if model.memory_efficient_inference is None:
        model.memory_efficient_inference = MemoryEfficientInference()
    budget_percent = PERCENT_PER_FRACTION * budget
    for layer, block in enumerate(find_global_blocks(aggregator)):
        setattr(
            block,
            SPARSE_LAYER_ATTRIBUTE,
            SparseLayer(layer, budget_percent),
        )
    for block in aggregator.frame_blocks:
        setattr(block, FUSED_FRAME_ATTRIBUTE, True)
    # the dispatchers run unpatched blocks and other models as LoopMap does
    memory_efficient_inference.run_global_block_chunked = run_global_block
    memory_efficient_inference.run_frame_block_chunked = run_frame_block
    return model


def uninstall(model: nn.Module) -> nn.Module:
    """Restore LoopMap's dense attention; the memory-efficient schedule that
    install() enabled stays on."""
    for block in find_global_blocks(model.aggregator):
        block.__dict__.pop(SPARSE_LAYER_ATTRIBUTE, None)
    for block in model.aggregator.frame_blocks:
        block.__dict__.pop(FUSED_FRAME_ATTRIBUTE, None)
    return model
