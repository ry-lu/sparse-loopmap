"""Fused Triton kernels for LoopMap blocks: the arithmetic of the block's
bf16-autocast forward with fewer passes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

NORM_ROW_BLOCK = 4  # rows per LayerNorm program
RESIDUAL_ROW_BLOCK = 8  # rows per residual-add program
HEAD_ROW_BLOCK = 64  # token rows per head-normalisation program
GELU_BLOCK, GELU_WARPS = 4096, 8  # elements and warps per GELU program
NUM_WARPS = 4  # warps of the other kernels, enough for their row tiles
# rows per frame of a global attention input: every token is in frame 0
UNFRAMED_ROWS = 1 << 30
# exact GELU: x Phi(x) = x (1 + erf(x / sqrt 2)) / 2
INVERSE_SQRT_TWO = tl.constexpr(0.7071067811865476)


@triton.jit
def _layer_norm_halves(low, high, WEIGHT, BIAS, eps, D: tl.constexpr):
    """LayerNorm over the D channels of rows split into two halves
    [rows, D / 2]."""
    half_dims = tl.arange(0, D // 2)
    mean = (tl.sum(low, 1) + tl.sum(high, 1)) / D
    low = low - mean[:, None]
    high = high - mean[:, None]
    inverse_std = 1.0 / tl.sqrt(
        (tl.sum(low * low, 1) + tl.sum(high * high, 1)) / D + eps
    )
    low = (
        low * inverse_std[:, None] * tl.load(WEIGHT + half_dims)[None, :]
        + tl.load(BIAS + half_dims)[None, :]
    )
    high = (
        high
        * inverse_std[:, None]
        * tl.load(WEIGHT + D // 2 + half_dims)[None, :]
        + tl.load(BIAS + D // 2 + half_dims)[None, :]
    )
    return low, high


@triton.jit
def _head_offset(
    token, h, rows_per_frame, frame_stride, head_stride, row_stride
):
    """Element offset of a token's head in a (frame, head, row) layout."""
    return (
        (token // rows_per_frame) * frame_stride
        + h * head_stride
        + (token % rows_per_frame) * row_stride
    )


@triton.jit
def _normalize_heads(
    PROJECTION,
    projection_stride,
    num_rows,
    Q_WEIGHT,
    Q_BIAS,
    K_WEIGHT,
    K_BIAS,
    SIN,
    COS,
    num_prefix,
    rows_per_frame,
    Q_OUT,
    K_OUT,
    V_OUT,
    frame_stride,
    head_stride,
    row_stride,
    KEY_POSITION,
    first_row,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_KEY_POSITION: tl.constexpr,
    HAS_KEYS: tl.constexpr,
):
    """q, k LayerNorm and optional RoPE in fp32 of one head of the qkv
    projection, written once in bf16."""
    h = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    half_dims = tl.arange(0, D // 2)
    source = PROJECTION + rows[:, None].to(tl.int64) * projection_stride + h * D
    token = (rows + first_row).to(tl.int64)
    query_destination = _head_offset(
        token, h, rows_per_frame, frame_stride, head_stride, row_stride
    )
    if HAS_KEY_POSITION:
        token = tl.load(KEY_POSITION + token, mask=is_row, other=0).to(tl.int64)
    key_destination = _head_offset(
        token, h, rows_per_frame, frame_stride, head_stride, row_stride
    )
    if HAS_ROPE:
        patch = rows % rows_per_frame - num_prefix
        is_patch = (patch >= 0) & is_row
        rope_offset = tl.where(is_patch, patch, 0)[:, None] * D
        sin_low = tl.load(
            SIN + rope_offset + half_dims[None, :],
            mask=is_patch[:, None],
            other=0.0,
        )
        sin_high = tl.load(
            SIN + rope_offset + D // 2 + half_dims[None, :],
            mask=is_patch[:, None],
            other=0.0,
        )
        cos_low = tl.load(
            COS + rope_offset + half_dims[None, :],
            mask=is_patch[:, None],
            other=1.0,
        )
        cos_high = tl.load(
            COS + rope_offset + D // 2 + half_dims[None, :],
            mask=is_patch[:, None],
            other=1.0,
        )
    for part in tl.static_range(3):  # q, k, v columns of the projection
        if part == 0 or HAS_KEYS:
            low = tl.load(
                source + part * H * D + half_dims[None, :],
                mask=is_row[:, None],
                other=0.0,
            ).to(tl.float32)
            high = tl.load(
                source + part * H * D + D // 2 + half_dims[None, :],
                mask=is_row[:, None],
                other=0.0,
            ).to(tl.float32)
            if part == 0:
                low, high = _layer_norm_halves(
                    low, high, Q_WEIGHT, Q_BIAS, eps, D
                )
                destination = Q_OUT + query_destination[:, None]
            elif part == 1:
                low, high = _layer_norm_halves(
                    low, high, K_WEIGHT, K_BIAS, eps, D
                )
                destination = K_OUT + key_destination[:, None]
            else:
                destination = V_OUT + key_destination[:, None]
            if HAS_ROPE and part < 2:
                low, high = (
                    low * cos_low - high * sin_low,
                    high * cos_high + low * sin_high,
                )
            tl.store(
                destination + half_dims[None, :],
                low.to(Q_OUT.dtype.element_ty),
                mask=is_row[:, None],
            )
            tl.store(
                destination + D // 2 + half_dims[None, :],
                high.to(Q_OUT.dtype.element_ty),
                mask=is_row[:, None],
            )


def normalize_heads(
    projection: torch.Tensor,
    attention: nn.Module,
    outputs: tuple[torch.Tensor, ...],
    strides: tuple[int, int, int],
    rows_per_frame: int = UNFRAMED_ROWS,
    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    key_position: torch.Tensor | None = None,
    first_row: int = 0,
) -> None:
    """Write the q (and k, v) heads of projection [M, 3C or C] into outputs at
    (frame, head, row) strides."""
    num_rows = projection.shape[0]
    H = attention.num_heads
    D = attention.qkv.in_features // H
    has_keys = len(outputs) == 3
    queries, keys, values = (
        outputs if has_keys else (outputs[0], outputs[0], outputs[0])
    )
    sin, cos = rope if rope is not None else (projection, projection)
    num_prefix = rows_per_frame - sin.shape[-2] if rope is not None else 0
    _normalize_heads[(triton.cdiv(num_rows, HEAD_ROW_BLOCK), H)](
        projection,
        projection.stride(0),
        num_rows,
        attention.q_norm.weight,
        attention.q_norm.bias,
        attention.k_norm.weight,
        attention.k_norm.bias,
        sin,
        cos,
        num_prefix,
        rows_per_frame,
        queries,
        keys,
        values,
        *strides,
        key_position if key_position is not None else projection,
        first_row,
        attention.q_norm.eps,
        H=H,
        D=D,
        BLOCK_ROWS=HEAD_ROW_BLOCK,
        HAS_ROPE=rope is not None,
        HAS_KEY_POSITION=key_position is not None,
        HAS_KEYS=has_keys,
        num_warps=NUM_WARPS,
    )


@triton.jit
def _layer_norm(
    INPUT,
    WEIGHT,
    BIAS,
    OUT,
    num_rows,
    stride_x,
    stride_out,
    eps,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """LayerNorm in fp32 over the C channels of a block of rows, stored in the
    output dtype."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    inputs = tl.load(
        INPUT + rows[:, None].to(tl.int64) * stride_x + channels[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    centered = inputs - (tl.sum(inputs, 1) / C)[:, None]
    inverse_std = 1.0 / tl.sqrt(tl.sum(centered * centered, 1) / C + eps)
    weight, bias = tl.load(WEIGHT + channels), tl.load(BIAS + channels)
    normalized = (
        centered * inverse_std[:, None] * weight[None, :] + bias[None, :]
    )
    tl.store(
        OUT + rows[:, None].to(tl.int64) * stride_out + channels[None, :],
        normalized.to(OUT.dtype.element_ty),
        mask=is_row[:, None],
    )


def layer_norm_to_bf16(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """LayerNorm (fp32 math) of x [M, C] as bf16, what autocast feeds the next
    linear layer."""
    num_rows, C = x.shape
    out = torch.empty(num_rows, C, device=x.device, dtype=torch.bfloat16)
    _layer_norm[(triton.cdiv(num_rows, NORM_ROW_BLOCK),)](
        x,
        norm.weight,
        norm.bias,
        out,
        num_rows,
        x.stride(0),
        out.stride(0),
        norm.eps,
        C=C,
        BLOCK_ROWS=NORM_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )
    return out


@triton.jit
def _add_scaled(
    X,
    UPDATE,
    GAMMA,
    num_rows,
    stride_x,
    stride_update,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """x += float(update) * gamma in place on a block of fp32 rows."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    pointers = X + rows[:, None].to(tl.int64) * stride_x + channels[None, :]
    update = tl.load(
        UPDATE + rows[:, None].to(tl.int64) * stride_update + channels[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    x = tl.load(pointers, mask=is_row[:, None], other=0.0)
    tl.store(
        pointers,
        x + update * tl.load(GAMMA + channels)[None, :],
        mask=is_row[:, None],
    )


def add_scaled_residual(
    x: torch.Tensor, update: torch.Tensor, gamma: torch.Tensor
) -> None:
    """x [M, C] fp32 += update [M, C] * gamma [C] in place, a LayerScale
    residual."""
    num_rows, C = x.shape
    _add_scaled[(triton.cdiv(num_rows, RESIDUAL_ROW_BLOCK),)](
        x,
        update,
        gamma,
        num_rows,
        x.stride(0),
        update.stride(0),
        C=C,
        BLOCK_ROWS=RESIDUAL_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )


@triton.jit
def _gelu(X, num_elements, BLOCK: tl.constexpr):
    """Exact (erf) GELU in fp32 math, in place on a bf16 buffer."""
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    is_element = offsets < num_elements
    x = tl.load(X + offsets, mask=is_element, other=0.0).to(tl.float32)
    tl.store(
        X + offsets,
        (0.5 * x * (1.0 + tl.math.erf(x * INVERSE_SQRT_TWO))).to(
            X.dtype.element_ty
        ),
        mask=is_element,
    )


def apply_mlp(mlp: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """LoopMap's Mlp (fc1, exact GELU, fc2) under bf16 autocast with the GELU
    in place."""
    activations = mlp.fc1(hidden)
    _gelu[(triton.cdiv(activations.numel(), GELU_BLOCK),)](
        activations, activations.numel(), BLOCK=GELU_BLOCK, num_warps=GELU_WARPS
    )
    return mlp.fc2(activations)


@triton.jit
def _add_scaled_layer_norm(
    X,
    UPDATE,
    GAMMA,
    WEIGHT,
    BIAS,
    OUT,
    num_rows,
    stride_x,
    stride_update,
    stride_out,
    eps,
    C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """x += update * gamma in place (fp32), then LayerNorm(x) stored as bf16:
    _add_scaled and _layer_norm in one pass over x, with the same bits."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = rows < num_rows
    channels = tl.arange(0, C)
    pointers = X + rows[:, None].to(tl.int64) * stride_x + channels[None, :]
    update = tl.load(
        UPDATE
        + rows[:, None].to(tl.int64) * stride_update
        + channels[None, :],
        mask=is_row[:, None],
        other=0.0,
    ).to(tl.float32)
    x = tl.load(pointers, mask=is_row[:, None], other=0.0)
    x = x + update * tl.load(GAMMA + channels)[None, :]
    tl.store(pointers, x, mask=is_row[:, None])
    centered = x - (tl.sum(x, 1) / C)[:, None]
    inverse_std = 1.0 / tl.sqrt(tl.sum(centered * centered, 1) / C + eps)
    weight, bias = tl.load(WEIGHT + channels), tl.load(BIAS + channels)
    normalized = (
        centered * inverse_std[:, None] * weight[None, :] + bias[None, :]
    )
    tl.store(
        OUT + rows[:, None].to(tl.int64) * stride_out + channels[None, :],
        normalized.to(OUT.dtype.element_ty),
        mask=is_row[:, None],
    )


def add_scaled_layer_norm(
    x: torch.Tensor,
    update: torch.Tensor,
    gamma: torch.Tensor,
    norm: nn.LayerNorm,
) -> torch.Tensor:
    """x [M, C] fp32 += update * gamma in place, then LayerNorm(x) as bf16."""
    num_rows, C = x.shape
    out = torch.empty(num_rows, C, device=x.device, dtype=torch.bfloat16)
    _add_scaled_layer_norm[(triton.cdiv(num_rows, NORM_ROW_BLOCK),)](
        x,
        update,
        gamma,
        norm.weight,
        norm.bias,
        out,
        num_rows,
        x.stride(0),
        update.stride(0),
        out.stride(0),
        norm.eps,
        C=C,
        BLOCK_ROWS=NORM_ROW_BLOCK,
        num_warps=NUM_WARPS,
    )
    return out


def finish_block(
    block: nn.Module, x: torch.Tensor, attended: torch.Tensor
) -> None:
    """The rest of a block after attention, in place on x [M, C] fp32:
    x += ls1(proj(a)), x += ls2(mlp(norm2(x))), the first residual fused into
    norm2."""
    hidden = add_scaled_layer_norm(
        x, block.attn.proj(attended), block.ls1.gamma, block.norm2
    )
    add_scaled_residual(x, apply_mlp(block.mlp, hidden), block.ls2.gamma)
