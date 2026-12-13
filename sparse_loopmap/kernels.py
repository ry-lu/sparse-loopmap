"""Sparse attention kernels: query clusters attend to a water-filled PPS sample
of the keys, ratio-corrected."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634  # exp(x) = exp2(x * LOG2E)
MIN_DIVISOR = 1e-30  # keeps a divisor of nonnegative sums positive
# running max of a fully masked block, so exp2(-inf - max) gives 0, not nan
MASKED_MAX = -1e30
# target cluster size: smaller costs more planning, larger fits members worse
QUERIES_PER_CLUSTER = 164
# cluster cap per head, bounding planning cost; more only lower the error
MAX_CLUSTERS = 800
# tiny inputs get at most one cluster per two queries, never single queries
MIN_CLUSTER_SIZE = 2
# at least two sampled keys per cluster, so tiny inputs still sample a tail
MIN_BUDGET = 2
# cheap Lloyd steps on the seeding pool after seeding
POOL_KMEANS_ITERATIONS = 8
# full Lloyd steps after the pool steps, so every query gets a fitted cluster
KMEANS_ITERATIONS = 1
# D^2 seeding draws the seeds in 4 batches, each against the earlier batches
SEEDING_ROUNDS = 4
# D^2 seeding draws from 64 random queries per cluster (k-means|| oversampling)
SEEDING_POOL_PER_CLUSTER = 64
# random keys per head for the start threshold; one exact step then finishes it
SUBSAMPLE_SIZE = 4096
# the systematic start u is drawn inside [1e-6, 1 - 1e-6], away from integers
START_MARGIN = 1e-6
# uniforms of the Gumbel draws stay below 1 - 1e-6, so -log(-log u) is finite
GUMBEL_MARGIN = 1e-6
# the sampler sums pi in exact int32 fixed point, so two keys never share a hit
PROBABILITY_BITS = 24
# per slot region: the systematic sample's possible extra hit and one rounding
SAFETY_SLOTS = 2
# the water-filling step keeps a tail even if the start saturates K keys
MIN_REMAINING_BUDGET = 1.0
# caps the water-filling step, so keys whose pi underflowed to 0 stay negligible
MAX_STEP_SCALE = 2.0**60
# key splits give the measure and sample passes enough programs to fill the GPU
PROGRAMS_PER_SM = 4
# splits share one start u, so each needs two budget keys for every row to hit
MIN_BUDGET_PER_SPLIT = 2
# k-means kernel tiles, tuned for speed
KMEANS_QUERY_BLOCK, KMEANS_CLUSTER_BLOCK = 128, 64
# planner kernel tiles, tuned for speed
ROW_BLOCK, MEASURE_KEY_BLOCK, SAMPLE_KEY_BLOCK = 64, 64, 32
# query rows per sampled-attention program, tuned for speed
QUERY_TILE = 64
# exact-key attention tiles and pipelining, tuned for speed
EXACT_QUERY_BLOCK, EXACT_KEY_BLOCK, EXACT_STAGES = 128, 64, 4
# key tile and pipelining of the exact-key attention through TMA descriptors
TMA_EXACT_KEY_BLOCK, TMA_EXACT_STAGES = 64, 4
# sampled-key attention tile and pipelining; slot lists pad to the tile
SAMPLED_KEY_BLOCK, SAMPLED_STAGES = 128, 3
NUM_WARPS = 4  # warps of every kernel
# register cap of the sample pass, so three programs share a multiprocessor
SAMPLE_MAX_REGISTERS = 168
# unused packed slot: key 0, pi = +inf, so -log2(pi) = -inf after unpacking
EMPTY_PACKED_SLOT = 0x7F800000 << 32
# attention sums the tail mass as p @ [is_tail] on 16 columns, narrowest MMA
TAIL_COLUMNS = tl.constexpr(16)
# constants above, readable inside Triton kernels
KERNEL_LOG2E = tl.constexpr(LOG2E)
KERNEL_MASKED_MAX = tl.constexpr(MASKED_MAX)
KERNEL_PROBABILITY_BITS = tl.constexpr(PROBABILITY_BITS)
# probability 1 in fixed point
KERNEL_PROBABILITY_ONE = tl.constexpr(float(2**PROBABILITY_BITS))
# fractional bits of a fixed-point sum
KERNEL_FRACTION_MASK = tl.constexpr(2**PROBABILITY_BITS - 1)


@dataclass(frozen=True)
class Layout:
    """Shapes shared by the planner kernels; a row is one (head, cluster)."""

    num_heads: int
    num_clusters: int
    num_keys: int  # candidate keys
    num_splits: int  # key splits of the measure and sample passes
    split_keys: int  # keys per split
    budget: int  # K, expected sampled keys per row

    @property
    def num_rows(self) -> int:
        return self.num_heads * self.num_clusters

    @property
    def grid(self) -> tuple[int, int, int]:
        return (
            self.num_heads,
            triton.cdiv(self.num_clusters, ROW_BLOCK),
            self.num_splits,
        )


@dataclass
class SampleDesign:
    """Inclusion probabilities pi = min(1, exp(score - threshold)) and the slot
    region of every split."""

    layout: Layout
    centroids: torch.Tensor  # [rows, D] bf16
    threshold: torch.Tensor  # [rows] log threshold tau
    region_start: torch.Tensor  # [splits, rows] first slot of each split's hits
    region_end: torch.Tensor  # [splits, rows]
    max_keys: int  # slots per row


@dataclass
class RatioCorrection:
    """Per row, in units where a tail key's centroid weight is its pi: the
    centroid's realised tail error."""

    # [rows] sum over the tail of pi - 1_S, exact minus sampled tail mass
    mass_gap: torch.Tensor
    value_gap: torch.Tensor  # [rows, D] sum over the tail of (pi - 1_S) v
    # [rows] tail hits, the centroid's sampled tail mass
    sample_mass: torch.Tensor


@dataclass
class Plan:
    """Sampled key slots of every (head, cluster), their ratio correction and
    the cluster of every query."""

    key_index: torch.Tensor  # [rows, max_keys] int32
    log_weight: torch.Tensor  # [rows, max_keys] -log2 pi, -inf on unused slots
    key_count: torch.Tensor  # [rows] int32 slots to scan
    correction: RatioCorrection
    assignment: torch.Tensor  # [heads, queries] int32 cluster of each query
    num_clusters: int
    max_keys: int


# ---------------------------------------------------------------------- k-means
@triton.jit
def _assign_clusters(
    Q,
    CENTROIDS,
    HALF_NORMS,
    ASSIGNMENT,
    BEST,
    SUMS,
    SIZES,
    stride_qh,
    stride_qn,
    N,
    G,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_CLUSTERS: tl.constexpr,
    D: tl.constexpr,
    HAS_SUMS: tl.constexpr,
):
    """Assign a block of one head's queries to the nearest centroid
    (best q.c - |c|^2 / 2), optionally Lloyd sums."""
    h = tl.program_id(0)
    query_ids = tl.program_id(1) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    is_query = query_ids < N
    dims = tl.arange(0, D)
    q = tl.load(
        Q
        + h.to(tl.int64) * stride_qh
        + query_ids[:, None].to(tl.int64) * stride_qn
        + dims[None, :],
        mask=is_query[:, None],
        other=0.0,
    )
    best = tl.full([BLOCK_QUERIES], float("-inf"), tl.float32)
    best_cluster = tl.zeros([BLOCK_QUERIES], tl.int32)
    for first_cluster in range(0, G, BLOCK_CLUSTERS):
        cluster_ids = first_cluster + tl.arange(0, BLOCK_CLUSTERS)
        is_cluster = cluster_ids < G
        c = tl.load(
            CENTROIDS + (h * G + cluster_ids)[:, None] * D + dims[None, :],
            mask=is_cluster[:, None],
            other=0.0,
        )
        half_norm = tl.load(
            HALF_NORMS + h * G + cluster_ids,
            mask=is_cluster,
            other=float("inf"),
        )
        s = tl.dot(q, tl.trans(c)) - half_norm[None, :]
        block_best = tl.max(s, 1)
        block_cluster = tl.argmax(s, 1).to(tl.int32) + first_cluster
        is_better = block_best > best
        best = tl.where(is_better, block_best, best)
        best_cluster = tl.where(is_better, block_cluster, best_cluster)
    tl.store(ASSIGNMENT + h * N + query_ids, best_cluster, mask=is_query)
    tl.store(BEST + h * N + query_ids, best, mask=is_query)
    # D^2 seeding needs only the best scores, so it skips the atomics
    if HAS_SUMS:
        destination = (h * G + best_cluster).to(tl.int64)
        tl.atomic_add(
            SUMS + destination[:, None] * D + dims[None, :],
            q.to(tl.float32),
            mask=is_query[:, None],
            sem="relaxed",
        )
        tl.atomic_add(
            SIZES + destination,
            tl.full([BLOCK_QUERIES], 1.0, tl.float32),
            mask=is_query,
            sem="relaxed",
        )


def assign_to_centroids(
    queries: torch.Tensor, centroids: torch.Tensor, has_sums: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest of the fp32 centroids [H, G, D] per query: assignment, best score
    and (has_sums) Lloyd sums and sizes."""
    H, N, D = queries.shape
    G = centroids.shape[1]
    assignment = torch.empty(H, N, device=queries.device, dtype=torch.int32)
    best = torch.empty(H, N, device=queries.device, dtype=torch.float32)
    sums = (
        torch.zeros(H * G, D, device=queries.device, dtype=torch.float32)
        if has_sums
        else best
    )
    sizes = (
        torch.zeros(H * G, device=queries.device, dtype=torch.float32)
        if has_sums
        else best
    )
    rounded = centroids.to(torch.bfloat16).reshape(H * G, D).contiguous()
    half_norms = (0.5 * (rounded.float() ** 2).sum(-1)).contiguous()
    _assign_clusters[(H, triton.cdiv(N, KMEANS_QUERY_BLOCK))](
        queries,
        rounded,
        half_norms,
        assignment,
        best,
        sums,
        sizes,
        queries.stride(0),
        queries.stride(1),
        N,
        G,
        BLOCK_QUERIES=KMEANS_QUERY_BLOCK,
        BLOCK_CLUSTERS=KMEANS_CLUSTER_BLOCK,
        D=D,
        HAS_SUMS=has_sums,
        num_warps=NUM_WARPS,
    )
    return assignment, best, sums, sizes


def seed_by_distance(
    queries: torch.Tensor, num_clusters: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched D^2 (k-means|| style) seeds from a random query pool, each batch
    drawn ~ distance^2 to the seeds."""
    H, N, D = queries.shape
    pool_size = min(N, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_index = torch.randperm(N, device=queries.device, generator=generator)
    pool = queries.index_select(1, pool_index[:pool_size])
    rounds = min(SEEDING_ROUNDS, num_clusters)
    batch_sizes = [
        num_clusters // rounds + (index < num_clusters % rounds)
        for index in range(rounds)
    ]
    seeds = pool[:, : batch_sizes[0]].float()
    squared_norm = pool.float().pow(2).sum(-1)
    for batch_size in batch_sizes[1:]:
        _, best, _, _ = assign_to_centroids(pool, seeds, has_sums=False)
        squared_distance = (squared_norm - 2 * best).clamp_min(MIN_DIVISOR)
        uniform = torch.rand(
            H, pool_size, device=queries.device, generator=generator
        )
        uniform.clamp_(MIN_DIVISOR, 1 - GUMBEL_MARGIN)
        # Gumbel top-k: drawn without replacement ~ squared distance
        drawn = (
            (squared_distance.log() - torch.log(-torch.log(uniform)))
            .topk(batch_size, -1)
            .indices
        )
        seeds = torch.cat(
            [seeds, pool.gather(1, drawn[..., None].expand(-1, -1, D)).float()],
            1,
        )
    return seeds, pool


def count_clusters(num_queries: int) -> int:
    """Clusters per head: one per QUERIES_PER_CLUSTER queries, at least 1, at
    most MAX_CLUSTERS."""
    return max(
        1,
        min(
            MAX_CLUSTERS,
            round(num_queries / QUERIES_PER_CLUSTER),
            num_queries // MIN_CLUSTER_SIZE,
        ),
    )


def cluster_queries(
    q: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head k-means of q [H, N, D]: the cluster of every query and the bf16
    centroids [H * G, D]."""
    H, N, D = q.shape
    centroids, pool = seed_by_distance(q, count_clusters(N), generator)
    for _ in range(POOL_KMEANS_ITERATIONS):
        _, _, sums, sizes = assign_to_centroids(pool, centroids)
        centroids = torch.where(
            sizes[:, None] > 0,
            sums / sizes.clamp_min(1)[:, None],
            centroids.reshape(-1, D),
        ).view(H, -1, D)
    for _ in range(KMEANS_ITERATIONS):
        assignment, _, sums, sizes = assign_to_centroids(q, centroids)
        is_filled = sizes[:, None] > 0
        centroids = torch.where(
            is_filled,
            sums / sizes.clamp_min(1)[:, None],
            centroids.reshape(-1, D),
        ).view(H, -1, D)
    return assignment, centroids.to(torch.bfloat16).reshape(-1, D).contiguous()


# -------------------------------------------------------------- planner kernels
@triton.jit
def _inclusion(s, threshold):
    """pi = min(1, exp(s - threshold)) for scores s [rows, keys]."""
    return tl.minimum(tl.exp2((s - threshold[:, None]) * KERNEL_LOG2E), 1.0)


@triton.jit
def _measure_keys(
    CENTROIDS,
    K,
    THRESHOLD,
    CERTAIN,
    TAIL,
    stride_kh,
    stride_kn,
    clusters_per_head,
    num_keys,
    scale,
    split_keys,
    num_rows,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    """Measure pass over one key split: count of certain keys (pi = 1) and tail
    sum of pi < 1 per row."""
    h = tl.program_id(0)
    split = tl.program_id(2)
    clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = clusters < clusters_per_head
    # masked rows alias cluster 0
    rows = h * clusters_per_head + tl.where(is_row, clusters, 0)
    dims = tl.arange(0, D)
    c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
    threshold = tl.load(THRESHOLD + rows)
    key_base = K + h.to(tl.int64) * stride_kh
    certain = tl.zeros([BLOCK_ROWS], tl.float32)
    tail = tl.zeros([BLOCK_ROWS], tl.float32)
    key_end = tl.minimum(num_keys, (split + 1) * split_keys)
    for start in range(split * split_keys, key_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < key_end
        k = tl.load(
            key_base
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        pi = tl.where(
            is_key[None, :],
            _inclusion(tl.dot(c, tl.trans(k)) * scale, threshold),
            0.0,
        )
        certain += tl.sum((pi >= 1.0).to(tl.float32), 1)
        tail += tl.sum(tl.where(pi < 1.0, pi, 0.0), 1)
    destination = split * num_rows + rows
    tl.store(CERTAIN + destination, certain, mask=is_row)
    tl.store(TAIL + destination, tail, mask=is_row)


@triton.jit
def _sample_keys(
    CENTROIDS,
    K,
    V,
    THRESHOLD,
    START_OFFSET,
    PACKED_SLOTS,
    REGION_START,
    REGION_END,
    MASS_GAP,
    VALUE_GAP,
    SAMPLE_MASS,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    clusters_per_head,
    num_keys,
    max_keys,
    scale,
    split_keys,
    num_rows,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    """Sample pass over one key split: systematic sample and the centroid's tail
    error sum (pi - 1_S) [1, v]."""
    h = tl.program_id(0)
    split = tl.program_id(2)
    clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    is_row = clusters < clusters_per_head
    rows = h * clusters_per_head + tl.where(is_row, clusters, 0)
    dims = tl.arange(0, D)
    c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
    threshold = tl.load(THRESHOLD + rows)
    start_fixed = (tl.load(START_OFFSET + rows) * KERNEL_PROBABILITY_ONE).to(
        tl.int32
    )
    # integer part of the running sum
    carry = tl.load(REGION_START + split * num_rows + rows).to(tl.int32)
    fraction = tl.zeros([BLOCK_ROWS], tl.int32)
    region_end = tl.load(REGION_END + split * num_rows + rows)
    key_base = K + h.to(tl.int64) * stride_kh
    value_base = V + h.to(tl.int64) * stride_vh
    slot_base = rows.to(tl.int64) * max_keys
    key_end = tl.minimum(num_keys, (split + 1) * split_keys)
    mass_gap = tl.zeros([BLOCK_ROWS], tl.float32)
    value_gap = tl.zeros([BLOCK_ROWS, D], tl.float32)
    sample_mass = tl.zeros([BLOCK_ROWS], tl.float32)
    for start in range(split * split_keys, key_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < key_end
        k = tl.load(
            key_base
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        pi = tl.where(
            is_key[None, :],
            _inclusion(tl.dot(c, tl.trans(k)) * scale, threshold),
            0.0,
        )
        # fixed-point sum below 2^30: hits tile exactly
        pi_fixed = (pi * KERNEL_PROBABILITY_ONE + 0.5).to(tl.int32)
        shifted = (
            fraction[:, None] + tl.cumsum(pi_fixed, 1) - start_fixed[:, None]
        )
        hits_through = shifted >> KERNEL_PROBABILITY_BITS
        hits_before = (shifted - pi_fixed) >> KERNEL_PROBABILITY_BITS
        slot = carry[:, None] + hits_through
        is_hit = (
            (hits_through > hits_before)
            & (pi > 0)
            & (slot < region_end[:, None])
            & (slot < max_keys)
            & (slot >= 0)
            & is_row[:, None]
        )
        # one predicated 64-bit store per hit: pi bits << 32 | key, unpacked after the pass
        packed = (pi.to(tl.int32, bitcast=True).to(tl.int64) << 32) | key_ids[
            None, :
        ].to(tl.int64)
        address = PACKED_SLOTS.to(tl.int64, bitcast=True) + (
            slot_base[:, None] + slot
        ) * 8
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $3, 0; "
            "@p st.global.b64 [$1], $2; mov.b32 $0, 0; }",
            "=r,l,l,r",
            [address, packed, is_hit.to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        block_sum = fraction + tl.sum(pi_fixed, 1)
        carry = carry + (block_sum >> KERNEL_PROBABILITY_BITS)
        fraction = block_sum & KERNEL_FRACTION_MASK
        is_tail = (pi < 1.0) & is_key[None, :] & is_row[:, None]
        # exact minus sampled tail term, x / pi = 1 on hits
        gap = tl.where(is_tail, pi - is_hit.to(tl.float32), 0.0)
        mass_gap += tl.sum(gap, 1)
        sample_mass += tl.sum((is_tail & is_hit).to(tl.float32), 1)
        values = tl.load(
            value_base
            + key_ids[:, None].to(tl.int64) * stride_vn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        # gap v as split bf16 (high + low) products, fresh accumulator per block
        gap_high = gap.to(values.dtype)
        block_value_gap = tl.dot(gap_high, values)
        value_gap += tl.dot(
            (gap - gap_high.to(tl.float32)).to(values.dtype),
            values,
            block_value_gap,
        )
    destination = split * num_rows + rows
    tl.store(MASS_GAP + destination, mass_gap, mask=is_row)
    tl.store(
        VALUE_GAP + destination[:, None] * D + dims[None, :],
        value_gap,
        mask=is_row[:, None],
    )
    tl.store(SAMPLE_MASS + destination, sample_mass, mask=is_row)


# ------------------------------------------------------------ attention kernels
@triton.jit
def _attend_exact(
    Q,
    K,
    V,
    OUT,
    LOG_SUM,
    stride_qh,
    stride_qn,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    M,
    scale_log2,
    exact_start,
    exact_end,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    """Dense attention of a block of queries over the exact keys: normalised
    fp32 output and base-2 log-sum-exp."""
    h = tl.program_id(1).to(tl.int64)
    query_ids = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    is_query = query_ids < M
    dims = tl.arange(0, D)
    q = tl.load(
        Q
        + h * stride_qh
        + query_ids[:, None].to(tl.int64) * stride_qn
        + dims[None, :],
        mask=is_query[:, None],
        other=0.0,
    )
    scaled_q = (q.to(tl.float32) * scale_log2).to(q.dtype)
    running_max = tl.full([BLOCK_QUERIES], KERNEL_MASKED_MAX, tl.float32)
    running_sum = tl.zeros([BLOCK_QUERIES], tl.float32)
    accumulator = tl.zeros([BLOCK_QUERIES, D], tl.float32)
    for start in range(exact_start, exact_end, BLOCK_KEYS):
        key_ids = start + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < exact_end
        k = tl.load(
            K
            + h * stride_kh
            + key_ids[:, None].to(tl.int64) * stride_kn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        x = tl.where(
            is_key[None, :], tl.dot(scaled_q, tl.trans(k)), float("-inf")
        )
        v = tl.load(
            V
            + h * stride_vh
            + key_ids[:, None].to(tl.int64) * stride_vn
            + dims[None, :],
            mask=is_key[:, None],
            other=0.0,
        )
        new_max = tl.maximum(running_max, tl.max(x, 1))
        rescale = tl.exp2(running_max - new_max)
        p = tl.exp2(x - new_max[:, None])
        running_sum = running_sum * rescale + tl.sum(p, 1)
        accumulator = tl.dot(p.to(v.dtype), v, accumulator * rescale[:, None])
        running_max = new_max
    has_mass = running_sum > 0
    out = accumulator / tl.where(has_mass, running_sum, 1.0)[:, None]
    log_sum = tl.where(
        has_mass,
        running_max + tl.log2(tl.where(has_mass, running_sum, 1.0)),
        float("-inf"),
    )
    tl.store(
        OUT + h * M * D + query_ids[:, None].to(tl.int64) * D + dims[None, :],
        out,
        mask=is_query[:, None],
    )
    tl.store(LOG_SUM + h * M + query_ids, log_sum, mask=is_query)


@triton.jit
def _attend_exact_tma(
    Q,
    K,
    V,
    OUT,
    LOG_SUM,
    stride_qh,
    stride_qn,
    stride_kh,
    stride_kn,
    M,
    scale_log2,
    exact_start,
    exact_end,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
):
    """_attend_exact with the full key blocks read by TMA descriptors and not
    masked, then one masked tail block, with the same bits."""
    h = tl.program_id(1).to(tl.int64)
    query_ids = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    is_query = query_ids < M
    dims = tl.arange(0, D)
    q = tl.load(
        Q
        + h * stride_qh
        + query_ids[:, None].to(tl.int64) * stride_qn
        + dims[None, :],
        mask=is_query[:, None],
        other=0.0,
    )
    scaled_q = (q.to(tl.float32) * scale_log2).to(q.dtype)
    running_max = tl.full([BLOCK_QUERIES], KERNEL_MASKED_MAX, tl.float32)
    running_sum = tl.zeros([BLOCK_QUERIES], tl.float32)
    accumulator = tl.zeros([BLOCK_QUERIES, D], tl.float32)
    num_keys = exact_end - exact_start
    first_key = h * stride_kh + exact_start * stride_kn
    key_blocks = tl.make_tensor_descriptor(
        K + first_key,
        shape=[num_keys, D],
        strides=[stride_kn, 1],
        block_shape=[BLOCK_KEYS, D],
    )
    value_blocks = tl.make_tensor_descriptor(
        V + first_key,
        shape=[num_keys, D],
        strides=[stride_kn, 1],
        block_shape=[BLOCK_KEYS, D],
    )
    full_end = (num_keys // BLOCK_KEYS) * BLOCK_KEYS
    for start in range(0, full_end, BLOCK_KEYS):
        x = tl.dot(scaled_q, tl.trans(key_blocks.load([start, 0])))
        v = value_blocks.load([start, 0])
        new_max = tl.maximum(running_max, tl.max(x, 1))
        rescale = tl.exp2(running_max - new_max)
        p = tl.exp2(x - new_max[:, None])
        running_sum = running_sum * rescale + tl.sum(p, 1)
        accumulator = tl.dot(p.to(v.dtype), v, accumulator * rescale[:, None])
        running_max = new_max
    if full_end < num_keys:
        key_ids = exact_start + full_end + tl.arange(0, BLOCK_KEYS)
        is_key = key_ids < exact_end
        offsets = h * stride_kh + key_ids[:, None].to(tl.int64) * stride_kn
        k = tl.load(K + offsets + dims[None, :], mask=is_key[:, None], other=0.0)
        x = tl.where(
            is_key[None, :], tl.dot(scaled_q, tl.trans(k)), float("-inf")
        )
        v = tl.load(V + offsets + dims[None, :], mask=is_key[:, None], other=0.0)
        new_max = tl.maximum(running_max, tl.max(x, 1))
        rescale = tl.exp2(running_max - new_max)
        p = tl.exp2(x - new_max[:, None])
        running_sum = running_sum * rescale + tl.sum(p, 1)
        accumulator = tl.dot(p.to(v.dtype), v, accumulator * rescale[:, None])
        running_max = new_max
    has_mass = running_sum > 0
    out = accumulator / tl.where(has_mass, running_sum, 1.0)[:, None]
    log_sum = tl.where(
        has_mass,
        running_max + tl.log2(tl.where(has_mass, running_sum, 1.0)),
        float("-inf"),
    )
    tl.store(
        OUT + h * M * D + query_ids[:, None].to(tl.int64) * D + dims[None, :],
        out,
        mask=is_query[:, None],
    )
    tl.store(LOG_SUM + h * M + query_ids, log_sum, mask=is_query)


@triton.jit
def _attend_sampled(
    Q,
    K,
    V,
    OUT,
    KEY_INDEX,
    LOG_WEIGHT,
    KEY_COUNT,
    TILE_ROW,
    TILE_QUERIES,
    NUM_TILES,
    EXACT_OUT,
    EXACT_LOG_SUM,
    MASS_GAP,
    VALUE_GAP,
    SAMPLE_MASS,
    stride_qh,
    stride_qn,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    stride_oh,
    stride_on,
    M,
    G,
    max_keys,
    scale_log2,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    D: tl.constexpr,
    HAS_EXACT: tl.constexpr = True,
):
    """One query tile of a (head, cluster): sampled keys from the exact-key
    softmax state, then the ratio correction."""
    tile = tl.program_id(0)
    if tile >= tl.load(NUM_TILES):
        return
    row = tl.load(TILE_ROW + tile)
    h = (row // G).to(tl.int64)
    dims = tl.arange(0, D)
    query_ids = tl.load(
        TILE_QUERIES + tile * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    ).to(tl.int64)
    q = tl.load(
        Q + h * stride_qh + query_ids[:, None] * stride_qn + dims[None, :]
    )
    scaled_q = (q.to(tl.float32) * scale_log2).to(q.dtype)
    if HAS_EXACT:
        # the exact part enters as weight 1 at its log-sum
        running_max = tl.load(EXACT_LOG_SUM + h * M + query_ids)
        running_sum = tl.full([BLOCK_QUERIES], 1.0, tl.float32)
        accumulator = tl.load(
            EXACT_OUT + h * M * D + query_ids[:, None] * D + dims[None, :]
        )
    else:
        running_max = tl.full([BLOCK_QUERIES], KERNEL_MASKED_MAX, tl.float32)
        running_sum = tl.zeros([BLOCK_QUERIES], tl.float32)
        accumulator = tl.zeros([BLOCK_QUERIES, D], tl.float32)
    tail_mass = tl.zeros([BLOCK_QUERIES], tl.float32)
    key_base = K + h * stride_kh
    value_base = V + h * stride_vh
    # unused slots hold key 0 with weight -inf, so loads need no mask
    slot_base = row.to(tl.int64) * max_keys
    for start in range(0, tl.load(KEY_COUNT + row), BLOCK_KEYS):
        slots = start + tl.arange(0, BLOCK_KEYS)
        key_ids = tl.load(KEY_INDEX + slot_base + slots).to(tl.int64)
        k = tl.load(key_base + key_ids[:, None] * stride_kn + dims[None, :])
        log_weight = tl.load(LOG_WEIGHT + slot_base + slots)
        x = tl.dot(scaled_q, tl.trans(k)) + log_weight[None, :]
        v = tl.load(value_base + key_ids[:, None] * stride_vn + dims[None, :])
        new_max = tl.maximum(running_max, tl.max(x, 1))
        new_max = tl.where(new_max == float("-inf"), KERNEL_MASKED_MAX, new_max)
        rescale = tl.exp2(running_max - new_max)
        accumulator = accumulator * rescale[:, None]
        running_sum = running_sum * rescale
        running_max = new_max
        p = tl.exp2(x - running_max[:, None])
        running_sum = running_sum + tl.sum(p, 1)
        p_low = p.to(v.dtype)
        # tail keys (pi < 1) have a positive log weight
        is_tail = tl.broadcast_to(
            (log_weight > 0).to(v.dtype)[:, None], (BLOCK_KEYS, TAIL_COLUMNS)
        )
        # each query's sampled tail mass, summed on tensor cores
        tail_mass = tail_mass * rescale + tl.sum(tl.dot(p_low, is_tail), 1) * (
            1.0 / TAIL_COLUMNS
        )
        accumulator = tl.dot(p_low, v, accumulator)
    # ratio = query's over centroid's sampled tail mass, in query units
    sample_mass = tl.load(SAMPLE_MASS + row)
    ratio = tl.where(sample_mass > 0, tail_mass / sample_mass, 0.0)
    accumulator += (
        ratio[:, None]
        * tl.load(VALUE_GAP + row.to(tl.int64) * D + dims)[None, :]
    )
    running_sum += ratio * tl.load(MASS_GAP + row)
    out = accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
    tl.store(
        OUT + h * stride_oh + query_ids[:, None] * stride_on + dims[None, :],
        out.to(OUT.dtype.element_ty),
    )


# ---------------------------------------------------------------- sample design
def allocate_descriptor_scratch(size: int, alignment: int, stream) -> torch.Tensor:
    """Global scratch Triton asks for to build device-side TMA descriptors."""
    return torch.empty(size, device="cuda", dtype=torch.int8)


@lru_cache(maxsize=8)
def count_multiprocessors(device_index: int) -> int:
    """Streaming multiprocessors of a GPU."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def round_up_to_key_tile(count: float) -> int:
    """count rounded up to whole sampled-attention key tiles."""
    return int(math.ceil(count / SAMPLED_KEY_BLOCK)) * SAMPLED_KEY_BLOCK


def make_layout(
    keys: torch.Tensor,
    num_clusters: int,
    budget_percent: float,
    num_candidates: int,
) -> Layout:
    """Budget and key splits: about PROGRAMS_PER_SM programs per SM, each split
    at least MIN_BUDGET_PER_SPLIT keys."""
    H = keys.shape[0]
    budget = min(
        num_candidates,
        max(MIN_BUDGET, int(round(budget_percent / 100 * num_candidates))),
    )
    blocks = triton.cdiv(num_candidates, MEASURE_KEY_BLOCK)
    programs = PROGRAMS_PER_SM * count_multiprocessors(keys.device.index or 0)
    programs_per_split = H * triton.cdiv(num_clusters, ROW_BLOCK)
    splits = max(
        1,
        min(
            blocks,
            triton.cdiv(programs, programs_per_split),
            budget // MIN_BUDGET_PER_SPLIT,
        ),
    )
    split_keys = triton.cdiv(blocks, splits) * MEASURE_KEY_BLOCK
    return Layout(
        H,
        num_clusters,
        num_candidates,
        triton.cdiv(num_candidates, split_keys),
        split_keys,
        budget,
    )


def estimate_start_threshold(
    centroids: torch.Tensor, keys: torch.Tensor, layout: Layout
) -> torch.Tensor:
    """Per row, the threshold water-filled on a key subsample: the fewest
    certain top keys that keep the rest below."""
    H, G, D = layout.num_heads, layout.num_clusters, centroids.shape[-1]
    scores = (
        torch.bmm(centroids.view(H, G, D), keys.transpose(1, 2))
        .float()
        .mul_(D**-0.5)
        .flatten(0, 1)
    )
    sampled_budget = layout.budget * scores.shape[1] / layout.num_keys
    # candidate counts t of certain keys
    certain = torch.arange(int(math.ceil(sampled_budget)), device=scores.device)
    top, top_index = scores.topk(len(certain), -1)
    log_rest_mass = torch.logsumexp(
        scores.scatter(1, top_index, float("-inf")), -1, keepdim=True
    )
    # log space: sink heads underflow exp
    log_top_suffix_mass = torch.logcumsumexp(top.flip(-1), -1).flip(-1)
    # mass of all but the top t keys
    log_tail_mass = torch.logaddexp(log_rest_mass, log_top_suffix_mass)
    # top t certain, the tail fills the rest
    thresholds = log_tail_mass - torch.log(sampled_budget - certain)
    # the largest non-certain key stays below the threshold
    is_fitting = top < thresholds
    # the last count always qualifies, so every row has a solution
    is_fitting[:, -1] = True
    first_fitting = is_fitting.float().argmax(-1, keepdim=True)
    return thresholds.gather(1, first_fitting)[:, 0].contiguous()


def measure_threshold(
    keys: torch.Tensor,
    layout: Layout,
    centroids: torch.Tensor,
    threshold: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure pass at one threshold per row: certain-key count and tail sum of
    pi per (split, row)."""
    splits, rows, D = layout.num_splits, layout.num_rows, keys.shape[-1]
    certain = torch.empty(splits, rows, device=keys.device)
    tail = torch.empty(splits, rows, device=keys.device)
    _measure_keys[layout.grid](
        centroids,
        keys,
        threshold,
        certain,
        tail,
        keys.stride(0),
        keys.stride(1),
        layout.num_clusters,
        layout.num_keys,
        D**-0.5,
        layout.split_keys,
        rows,
        BLOCK_ROWS=ROW_BLOCK,
        BLOCK_KEYS=MEASURE_KEY_BLOCK,
        D=D,
        num_warps=NUM_WARPS,
    )
    return certain, tail


def design_samples(
    keys: torch.Tensor,
    centroids: torch.Tensor,
    layout: Layout,
    generator: torch.Generator,
) -> SampleDesign:
    """Threshold and slot regions of every row: one exact water-filling step
    from the subsample's start threshold."""
    subsample_size = min(layout.num_keys, SUBSAMPLE_SIZE)
    subsample_index = torch.randperm(
        layout.num_keys, device=keys.device, generator=generator
    )[:subsample_size]
    start = estimate_start_threshold(
        centroids, keys.index_select(1, subsample_index), layout
    )
    certain, tail = measure_threshold(keys, layout, centroids, start)
    # certain + sum min(1, c e^s) is concave in c = exp(-tau): the step is <= K
    scale = (
        (layout.budget - certain.sum(0)).clamp_min(MIN_REMAINING_BUDGET)
        / tail.sum(0).clamp_min(MIN_DIVISOR)
    ).clamp_max(MAX_STEP_SCALE)
    # each split's tangent bounds its hits
    region_sizes = torch.floor(certain + scale[None] * tail) + SAFETY_SLOTS
    region_end = region_sizes.cumsum(0)
    # one host sync per plan
    max_keys = round_up_to_key_tile(float(region_end[-1].max()))
    return SampleDesign(
        layout,
        centroids,
        (start - scale.log()).contiguous(),
        (region_end - region_sizes).contiguous(),
        region_end.contiguous(),
        max_keys,
    )


def draw_samples(
    keys: torch.Tensor,
    values: torch.Tensor,
    design: SampleDesign,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, RatioCorrection]:
    """Sample pass: one systematic sample per row (one start u), its slots and
    the centroid's realised tail error."""
    layout, D = design.layout, keys.shape[-1]
    splits, rows = layout.num_splits, layout.num_rows
    packed_slots = torch.full(
        (rows, design.max_keys),
        EMPTY_PACKED_SLOT,
        device=keys.device,
        dtype=torch.int64,
    )
    key_count = design.region_end[-1].clamp(0, design.max_keys).to(torch.int32)
    start_offset = torch.rand(
        rows, device=keys.device, generator=generator
    ).clamp_(START_MARGIN, 1 - START_MARGIN)
    mass_gap = torch.zeros(splits, rows, device=keys.device)
    sample_mass = torch.zeros(splits, rows, device=keys.device)
    value_gap = torch.zeros(splits, rows, D, device=keys.device)
    _sample_keys[layout.grid](
        design.centroids,
        keys,
        values,
        design.threshold,
        start_offset,
        packed_slots,
        design.region_start,
        design.region_end,
        mass_gap,
        value_gap,
        sample_mass,
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        layout.num_clusters,
        layout.num_keys,
        design.max_keys,
        D**-0.5,
        layout.split_keys,
        rows,
        BLOCK_ROWS=ROW_BLOCK,
        BLOCK_KEYS=SAMPLE_KEY_BLOCK,
        D=D,
        num_warps=NUM_WARPS,
        maxnreg=SAMPLE_MAX_REGISTERS,
    )
    log_weight = (packed_slots >> 32).to(torch.int32).view(torch.float32)
    key_index = packed_slots.to(torch.int32)  # the low 32 bits
    torch.log2_(log_weight).neg_()  # pi -> -log2(pi); unused slots +inf -> -inf
    correction = RatioCorrection(
        mass_gap.sum(0), value_gap.sum(0).contiguous(), sample_mass.sum(0)
    )
    return key_index, log_weight, key_count, correction


@torch.no_grad()
def make_plan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    budget_percent: float,
    num_candidates: int,
    generator: torch.Generator,
) -> Plan:
    """Sampled keys for attend(): q, k, v [H, N, D] bf16; K is budget_percent of
    the first num_candidates keys."""
    assignment, centroids = cluster_queries(q, generator)
    layout = make_layout(
        k, centroids.shape[0] // q.shape[0], budget_percent, num_candidates
    )
    design = design_samples(k, centroids, layout, generator)
    key_index, log_weight, key_count, correction = draw_samples(
        k, v, design, generator
    )
    return Plan(
        key_index,
        log_weight,
        key_count,
        correction,
        assignment,
        layout.num_clusters,
        design.max_keys,
    )


# -------------------------------------------------------------------- attention
def tile_queries(
    assignment: torch.Tensor, num_clusters: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Query ids sorted by (head, cluster), each cluster padded to whole tiles;
    the tile count stays on the device."""
    H, M = assignment.shape
    rows, device = H * num_clusters, assignment.device
    row_of_query = (
        assignment.long()
        + (torch.arange(H, device=device) * num_clusters)[:, None]
    ).reshape(-1)
    order = torch.argsort(row_of_query, stable=True)
    sizes = torch.zeros(rows, dtype=torch.long, device=device)
    # unlike bincount, no host sync
    sizes.scatter_add_(0, row_of_query, torch.ones_like(row_of_query))
    zero = torch.zeros(1, dtype=torch.long, device=device)
    query_offsets = torch.cat([zero, sizes.cumsum(0)])
    tile_offsets = torch.cat(
        [zero, ((sizes + QUERY_TILE - 1) // QUERY_TILE).cumsum(0)]
    )
    max_tiles = H * triton.cdiv(M, QUERY_TILE) + rows
    tiles = torch.arange(max_tiles, device=device)
    tile_row = torch.searchsorted(
        tile_offsets[1:], tiles, right=True
    ).clamp_max(rows - 1)
    tile_in_row = tiles - tile_offsets[tile_row]
    slot = (
        tile_in_row[:, None] * QUERY_TILE
        + torch.arange(QUERY_TILE, device=device)[None]
    )
    # padding repeats the cluster's last query
    rank = torch.minimum(slot, (sizes[tile_row] - 1).clamp_min(0)[:, None])
    flat = (query_offsets[tile_row][:, None] + rank).clamp_max(H * M - 1)
    tile_query_ids = (order[flat] % M).to(torch.int32).reshape(-1).contiguous()
    return (
        tile_row.to(torch.int32).contiguous(),
        tile_query_ids,
        tile_offsets[-1:].to(torch.int32),
        max_tiles,
    )


@torch.no_grad()
def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: Plan,
    first_query: int = 0,
    exact_start: int = 0,
    exact_end: int = 0,
) -> torch.Tensor:
    """Attention [M, H, D] of queries first_query.. (q [H, M, D]) over the
    planned keys and the exact keys of k, v."""
    H, M, D = q.shape
    scale_log2 = D**-0.5 * LOG2E
    has_exact = exact_end > exact_start
    exact_out = torch.empty(
        (H, M, D) if has_exact else (1,), device=q.device, dtype=torch.float32
    )
    exact_log_sum = torch.empty(
        (H, M) if has_exact else (1,), device=q.device, dtype=torch.float32
    )
    if has_exact and k.stride() == v.stride():
        triton.set_allocator(allocate_descriptor_scratch)
        _attend_exact_tma[(triton.cdiv(M, EXACT_QUERY_BLOCK), H)](
            q,
            k,
            v,
            exact_out,
            exact_log_sum,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            M,
            scale_log2,
            exact_start,
            exact_end,
            BLOCK_QUERIES=EXACT_QUERY_BLOCK,
            BLOCK_KEYS=TMA_EXACT_KEY_BLOCK,
            D=D,
            num_warps=NUM_WARPS,
            num_stages=TMA_EXACT_STAGES,
        )
    elif has_exact:
        _attend_exact[(triton.cdiv(M, EXACT_QUERY_BLOCK), H)](
            q,
            k,
            v,
            exact_out,
            exact_log_sum,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            M,
            scale_log2,
            exact_start,
            exact_end,
            BLOCK_QUERIES=EXACT_QUERY_BLOCK,
            BLOCK_KEYS=EXACT_KEY_BLOCK,
            D=D,
            num_warps=NUM_WARPS,
            num_stages=EXACT_STAGES,
        )
    tile_row, tile_query_ids, num_tiles, max_tiles = tile_queries(
        plan.assignment[:, first_query : first_query + M], plan.num_clusters
    )
    out = torch.empty(M, H, D, device=q.device, dtype=q.dtype)
    head_major_out = out.permute(1, 0, 2)
    correction = plan.correction
    _attend_sampled[(max_tiles,)](
        q,
        k,
        v,
        head_major_out,
        plan.key_index,
        plan.log_weight,
        plan.key_count,
        tile_row,
        tile_query_ids,
        num_tiles,
        exact_out,
        exact_log_sum,
        correction.mass_gap,
        correction.value_gap,
        correction.sample_mass,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        head_major_out.stride(0),
        head_major_out.stride(1),
        M,
        plan.num_clusters,
        plan.max_keys,
        scale_log2,
        BLOCK_QUERIES=QUERY_TILE,
        BLOCK_KEYS=SAMPLED_KEY_BLOCK,
        D=D,
        HAS_EXACT=has_exact,
        num_warps=NUM_WARPS,
        num_stages=SAMPLED_STAGES,
    )
    return out
