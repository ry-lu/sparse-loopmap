"""The sparse attention kernels (``sparse_loopmap/kernels.py``) against float64
replicas and dense attention, on synthetic view-major layers whose keys repeat a
per-view template with noise and whose last EXACT_KEYS keys are attended
exactly.

Summary of tests in this file:
- test_no_drops_no_collisions: at budgets of 1 and 5 percent of the tokens, one
  sample has no full slot region, no region past max_keys, no repeated key in a
  row and no tail slot whose stored weight differs from its key's replica pi
  beyond fp32 rounding;
  the filled slots match the expected sum of pi within three standard
  deviations of the split spread.
- test_inclusion_probabilities: over DRAWS starts u of one design, keys with
  replica pi above one are included in every draw exactly once, and the
  inclusion frequencies of more than MIN_TAIL_KEYS tail keys match their pi
  (mean squared z-score below MAX_CHI_SQUARE_PER_DOF, every |z| below
  MAX_ABSOLUTE_Z).
- test_waterfill_threshold_near_budget: after one water-filling step, the
  relative deviation sum pi / K - 1 of every row is below BUDGET_OVERSHOOT, its
  median above -BUDGET_MEDIAN_DEFICIT and its minimum above -BUDGET_MAX_DEFICIT.
- test_sharp_heads_keep_the_budget: with queries scaled by SHARP_SCALE, so exp
  underflows in fp32 on the subsample tail, the relative deviation of every row
  is below SHARP_MAX_OVERSHOOT and its mean within SHARP_MEAN_ERROR of zero.
- test_distance_seeding_covers_a_small_distant_group: for SEEDING_DRAWS seeds,
  k-means puts a centroid within sqrt(dim) of a group of SEEDING_GROUP_SHARE of
  the queries offset by GROUP_OFFSET.
- test_ratio_gaps: per head, the sampled tail mass equals the stored tail hit
  count exactly, and the mass and value gaps equal float64 sums of
  (pi - 1_S) and (pi - 1_S) v over the replica tail within GAP_TOLERANCE
  (rows with a key near pi = 1 excluded).
- test_attend_matches_float64_replica: on CHECK_QUERIES random queries, attend()
  equals the ratio-corrected estimate recomputed in float64 on the same plan
  (median relative error below MEDIAN_TOLERANCE, 99th percentile below
  P99_TOLERANCE).
- test_full_budget_equals_dense: for 1, 2 and 16 views at a budget of all
  candidate keys, attend() matches float32 dense attention (median relative
  error below MEDIAN_TOLERANCE, largest below P99_TOLERANCE).
- test_tiny_inputs: for 1, 2 and 8 views of 337 tokens, the budget is at least
  MIN_BUDGET, there is at least one cluster, every row scans and fills at least
  one slot, and the outputs are finite.
- test_chunked_attend_is_bitwise_identical: attending the queries in three
  chunks with one plan gives bitwise the output of one call.

Every test is marked `cuda` and skipped without CUDA.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as functional

from sparse_loopmap import kernels

DEVICE = "cuda"  # the Triton kernels run on CUDA
SEED = 31  # seed of the planner generators
# key template spread; every 32nd position is dull
TEMPLATE_SCALE, DULL_SCALE, DULL_STRIDE = 1.2, 0.2, 32
# queries are sharpened template keys; noise around each copy
QUERY_SCALE, NOISE_SCALE = 1.5, 0.5
# keys with pi strictly between are tail keys for the chi-square
TAIL_LOW, TAIL_HIGH = 0.01, 0.99
# the last keys of the synthetic layer are attended exactly, not sampled
EXACT_KEYS = 64
DRAWS = 4000  # systematic samples of the inclusion-frequency test
# replica pi (torch fp32) and kernel pi (tl.dot) differ by rounding near pi = 1
CERTAIN_MARGIN = 1e-3
# one water-filling step lands at or just below K
BUDGET_MEDIAN_DEFICIT, BUDGET_MAX_DEFICIT = 0.005, 0.05
BUDGET_OVERSHOOT = 1e-4  # fp32 rounding of sum pi above K
# stored fp32 pi vs replica pi, fp32 rounding
SLOT_RELATIVE_TOLERANCE, SLOT_ABSOLUTE_TOLERANCE = 1e-3, 1e-7
# the inclusion test needs many keys with 0.01 < pi < 0.99 for its chi-square
MIN_TAIL_KEYS = 1000
# binomial frequencies of 4000 draws over thousands of keys
MAX_CHI_SQUARE_PER_DOF, MAX_ABSOLUTE_Z = 1.15, 6.0
# keeps the z-score of a key with pi in {0, 1} finite
MIN_STANDARD_ERROR = 1e-12
# queries scaled up so score gaps exceed the fp32 range of exp(s - s_max)
SHARP_SCALE = 40.0
# such rows are nearly top-K, so subsample rank noise dominates
SHARP_MAX_OVERSHOOT, SHARP_MEAN_ERROR = 0.5, 0.05
# a small query group this far from the rest dominates every D^2 draw
GROUP_OFFSET = 16.0
# 16 uniform seeds often miss a group of SEEDING_GROUP_SHARE of the queries
SEEDING_CLUSTERS, SEEDING_GROUP_SHARE, SEEDING_DRAWS = 16, 0.01, 8
# fused gap totals vs float64, relative to the summed tail pi (and tail pi |v|)
GAP_TOLERANCE = 1e-5
# queries whose ratio-corrected output is recomputed in float64
CHECK_QUERIES = 256
# bf16 outputs and bf16 dot products vs float64
MEDIAN_TOLERANCE, P99_TOLERANCE = 4e-3, 2e-2
LOG2 = 0.6931471805599453  # 2^x = exp(x ln 2) in the float64 replica
# key slots, log weights, slot counts and ratio correction of one sample
SampleDraw = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, kernels.RatioCorrection
]


def skip_without_cuda() -> None:
    """Skip the calling test when no CUDA GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("the Triton kernels need a CUDA GPU")


def make_generator(seed: int = SEED) -> torch.Generator:
    """A CUDA generator with a fixed seed."""
    return torch.Generator(device=DEVICE).manual_seed(seed)


def make_layer(
    heads: int = 4,
    views: int = 512,
    view_tokens: int = 256,
    queries_per_token: float = 0.25,
    dim: int = 64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """View-major q, k, v whose key distribution repeats per view, as in
    multi-view inputs; candidates and tokens."""
    generator = make_generator(seed)
    template = (
        torch.randn(heads, view_tokens, dim, device=DEVICE, generator=generator)
        * TEMPLATE_SCALE
    )
    # positions a regular stride would see are the dull ones
    template[:, ::DULL_STRIDE] *= DULL_SCALE
    num_tokens = views * view_tokens
    noise = torch.randn(
        heads, num_tokens, dim, device=DEVICE, generator=generator
    )
    k = template.repeat(1, views, 1) + NOISE_SCALE * noise
    picks = torch.randint(
        0,
        view_tokens,
        (int(num_tokens * queries_per_token),),
        device=DEVICE,
        generator=generator,
    )
    query_noise = torch.randn(
        heads, len(picks), dim, device=DEVICE, generator=generator
    )
    q = template[:, picks] * QUERY_SCALE + NOISE_SCALE * query_noise
    v = torch.randn(heads, num_tokens, dim, device=DEVICE, generator=generator)
    q, k, v = (tensor.to(torch.bfloat16).contiguous() for tensor in (q, k, v))
    return q, k, v, num_tokens - EXACT_KEYS, num_tokens


def design_and_draw(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    percent: float,
    num_candidates: int,
) -> tuple[kernels.SampleDesign, SampleDraw]:
    """Clusters, design and one systematic sample from one generator."""
    generator = make_generator()
    _, centroids = kernels.cluster_queries(q, generator)
    layout = kernels.make_layout(
        k, centroids.shape[0] // q.shape[0], percent, num_candidates
    )
    design = kernels.design_samples(k, centroids, layout, generator)
    return design, kernels.draw_samples(k, v, design, generator)


def select_head_rows(layout: kernels.Layout, head: int) -> slice:
    """The rows (clusters) of one head."""
    return slice(head * layout.num_clusters, (head + 1) * layout.num_clusters)


@torch.no_grad()
def replicate_pi(
    design: kernels.SampleDesign, k: torch.Tensor, head: int
) -> torch.Tensor:
    """[clusters, candidates] fp32 exp(score - tau) of one head, before clamping
    at 1."""
    layout = design.layout
    scores = (
        design.centroids[select_head_rows(layout, head)].float()
        @ k[head, : layout.num_keys].float().T
    )
    return torch.exp(
        scores * k.shape[-1] ** -0.5
        - design.threshold[select_head_rows(layout, head), None]
    )


def compute_budget_deviation(
    design: kernels.SampleDesign, k: torch.Tensor
) -> torch.Tensor:
    """sum pi / K - 1 of every row."""
    sizes = [
        replicate_pi(design, k, head).clamp(max=1.0).double().sum(-1)
        for head in range(design.layout.num_heads)
    ]
    return torch.cat(sizes) / design.layout.budget - 1


@torch.no_grad()
def count_sample_faults(
    design: kernels.SampleDesign, sample: SampleDraw, k: torch.Tensor
) -> dict[str, float]:
    """Full slot regions, repeated keys and slots whose weight is another key's
    pi, and filled over expected slots."""
    key_index, log_weight, _, _ = sample
    layout, max_keys = design.layout, design.max_keys
    is_filled = log_weight > float("-inf")
    slot = torch.arange(max_keys, device=DEVICE)
    start, end = (
        design.region_start.clamp(max=max_keys),
        design.region_end.clamp(max=max_keys),
    )
    num_full_regions = 0
    for split in range(layout.num_splits):
        is_inside = (slot[None] >= start[split][:, None]) & (
            slot[None] < end[split][:, None]
        )
        capacity = end[split] - start[split]
        num_full_regions += int(
            (
                ((is_filled & is_inside).sum(-1) >= capacity) & (capacity > 0)
            ).sum()
        )
    expected, duplicates, mismatches = 0.0, 0, 0
    for head in range(layout.num_heads):
        rows = select_head_rows(layout, head)
        pi = replicate_pi(design, k, head).clamp(max=1.0)
        expected += float(pi.double().sum())
        slot_keys = key_index[rows].long()
        pi_of_slot = pi.gather(1, slot_keys)
        is_wrong = (
            pi_of_slot - torch.exp2(-log_weight[rows])
        ).abs() > SLOT_RELATIVE_TOLERANCE * pi_of_slot + SLOT_ABSOLUTE_TOLERANCE
        mismatches += int(
            is_wrong[is_filled[rows] & (log_weight[rows] > 0)].sum()
        )
        sorted_key_ids = (
            torch.where(is_filled[rows], slot_keys, -1 - slot[None])
            .sort(-1)
            .values
        )
        duplicates += int(
            (
                (sorted_key_ids[:, 1:] == sorted_key_ids[:, :-1])
                & (sorted_key_ids[:, 1:] >= 0)
            ).sum()
        )
    return dict(
        full=num_full_regions,
        duplicates=duplicates,
        mismatches=mismatches,
        ratio=float(is_filled.sum()) / expected,
        expected=expected,
        over_max_keys=int((design.region_end[-1] > max_keys).sum()),
    )


def compute_dense_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Dense attention [N, H, D] in float32."""
    return functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float()
    ).transpose(0, 1)


def compute_relative_errors(
    estimate: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Per-query relative L2 error of [N, H, D] outputs."""
    return (estimate.float() - reference).norm(dim=-1) / reference.norm(dim=-1)


# ---------------------------------------------------------------------- sampler
@pytest.mark.cuda
@pytest.mark.parametrize("percent", [1.0, 5.0])
def test_no_drops_no_collisions(percent: float) -> None:
    """Filled slots match sum pi; no region is full, no key repeats, every slot
    holds its own key's pi."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer()
    design, sample = design_and_draw(
        q, k, v, percent * num_tokens / num_candidates, num_candidates
    )
    faults = count_sample_faults(design, sample, k)
    # a row's splits share u, so its hits deviate by up to 1 per split
    split_spread = design.layout.num_splits / 2
    tolerance = (
        3 * design.layout.num_rows**0.5 * split_spread / faults["expected"]
    )
    assert (
        faults["full"]
        == faults["over_max_keys"]
        == faults["duplicates"]
        == faults["mismatches"]
        == 0
    ), faults
    assert abs(faults["ratio"] - 1) < tolerance, faults


@pytest.mark.cuda
def test_inclusion_probabilities() -> None:
    """Over many starts u of one design, each key's empirical inclusion
    frequency is its pi."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer(heads=2, views=64)
    design, _ = design_and_draw(
        q, k, v, 2.0 * num_tokens / num_candidates, num_candidates
    )
    rows = select_head_rows(design.layout, 0)
    counts = torch.zeros(
        design.layout.num_clusters, num_candidates, device=DEVICE
    )
    for seed in range(DRAWS):
        key_index, log_weight, _, _ = kernels.draw_samples(
            k, v, design, make_generator(seed)
        )
        counts.scatter_add_(
            1,
            key_index[rows].long(),
            (log_weight[rows] > float("-inf")).float(),
        )
    raw = replicate_pi(design, k, 0)
    pi = raw.clamp(max=1.0)
    z = (counts / DRAWS - pi) / torch.sqrt(pi * (1 - pi) / DRAWS).clamp_min(
        MIN_STANDARD_ERROR
    )
    is_tail = (pi > TAIL_LOW) & (pi < TAIL_HIGH)
    is_certain = raw >= 1 + CERTAIN_MARGIN
    assert int(is_tail.sum()) > MIN_TAIL_KEYS and int(is_certain.sum()) > 0
    # certain keys are in every draw, exactly once
    assert (
        float(counts[is_certain].min())
        == float(counts[is_certain].max())
        == DRAWS
    )
    assert float(z[is_tail].pow(2).mean()) < MAX_CHI_SQUARE_PER_DOF
    assert float(z[is_tail].abs().max()) < MAX_ABSOLUTE_Z


@pytest.mark.cuda
def test_waterfill_threshold_near_budget() -> None:
    """One water-filling step gives sum pi at or just below K."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer()
    design, _ = design_and_draw(
        q, k, v, 2.0 * num_tokens / num_candidates, num_candidates
    )
    relative = compute_budget_deviation(design, k)
    assert float(relative.max()) < BUDGET_OVERSHOOT, float(relative.max())
    assert float(-relative.median()) < BUDGET_MEDIAN_DEFICIT, float(
        relative.median()
    )
    assert float(-relative.min()) < BUDGET_MAX_DEFICIT, float(relative.min())


@pytest.mark.cuda
def test_sharp_heads_keep_the_budget() -> None:
    """Sink-like heads whose subsample tail underflows exp in fp32 still
    water-fill to sum pi ~ K on average."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer()
    design, _ = design_and_draw(
        q * SHARP_SCALE, k, v, 2.0 * num_tokens / num_candidates, num_candidates
    )
    relative = compute_budget_deviation(design, k)
    assert float(relative.max()) < SHARP_MAX_OVERSHOOT, float(relative.max())
    assert abs(float(relative.mean())) < SHARP_MEAN_ERROR, float(
        relative.mean()
    )


@pytest.mark.cuda
def test_distance_seeding_covers_a_small_distant_group() -> None:
    """D^2 seeding puts a centroid on a 1 % group far from the rest, which
    uniform seeds often miss."""
    skip_without_cuda()
    generator = make_generator(0)
    dim, num_queries = 64, SEEDING_CLUSTERS * kernels.QUERIES_PER_CLUSTER
    q = torch.randn(1, num_queries, dim, device=DEVICE, generator=generator)
    q[0, : round(SEEDING_GROUP_SHARE * num_queries)] += GROUP_OFFSET
    q = (
        q[:, torch.randperm(num_queries, device=DEVICE, generator=generator)]
        .to(torch.bfloat16)
        .contiguous()
    )
    for seed in range(SEEDING_DRAWS):
        _, centroids = kernels.cluster_queries(q, make_generator(seed))
        assert (
            float((centroids.float() - GROUP_OFFSET).norm(dim=-1).min())
            < dim**0.5
        ), seed


# ------------------------------------------------------------- ratio correction
@pytest.mark.cuda
def test_ratio_gaps() -> None:
    """Fused gap totals of the sample pass vs float64 sums over the replica tail
    and the stored tail hits."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer()
    design, (key_index, log_weight, _, correction) = design_and_draw(
        q, k, v, 2.0 * num_tokens / num_candidates, num_candidates
    )
    for head in range(design.layout.num_heads):
        rows = select_head_rows(design.layout, head)
        values = v[head, :num_candidates].double()
        raw = replicate_pi(design, k, head)
        # replica and kernel may disagree on a key with pi near 1
        is_near_one = ((raw - 1).abs() < CERTAIN_MARGIN).any(-1)
        is_tail_hit = (log_weight[rows] > 0) & (log_weight[rows] < float("inf"))
        hits = torch.zeros_like(raw, dtype=torch.float64).scatter_add_(
            1, key_index[rows].long(), is_tail_hit.double()
        )
        tail_pi = torch.where(raw < 1.0, raw, 0.0).double()
        mass_error = (
            correction.mass_gap[rows].double() - (tail_pi - hits).sum(-1)
        ).abs() / tail_pi.sum(-1).clamp_min(1.0)
        value_error = (
            correction.value_gap[rows].double() - (tail_pi - hits) @ values
        ).norm(dim=-1) / (tail_pi @ values.abs()).norm(dim=-1).clamp_min(1.0)
        assert torch.equal(correction.sample_mass[rows].double(), hits.sum(-1))
        assert float(mass_error[~is_near_one].max()) < GAP_TOLERANCE
        assert float(value_error[~is_near_one].max()) < GAP_TOLERANCE


@pytest.mark.cuda
def test_attend_matches_float64_replica() -> None:
    """attend() vs the ratio-corrected estimate (N + R dA_v) / (Z + R dA_m)
    recomputed in float64 on the same plan."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer()
    plan = kernels.make_plan(
        q,
        k,
        v,
        1.0 * num_tokens / num_candidates,
        num_candidates,
        make_generator(),
    )
    out = kernels.attend(q, k, v, plan, 0, num_candidates, num_tokens)
    queries = torch.randperm(
        q.shape[1], generator=torch.Generator().manual_seed(0)
    )[:CHECK_QUERIES].to(DEVICE)
    correction, errors = plan.correction, []
    for head in range(q.shape[0]):
        rows = head * plan.num_clusters + plan.assignment[head, queries].long()
        keys, values = k[head].double(), v[head].double()
        scores = (q[head, queries].double() @ keys.T) * q.shape[-1] ** -0.5
        reference_max = scores.max(-1, keepdim=True).values
        exact = torch.exp(scores[:, num_candidates:] - reference_max)
        log_weight = plan.log_weight[rows].double()
        slot_keys = plan.key_index[rows].long()
        sampled = torch.where(
            log_weight > float("-inf"),
            torch.exp(
                scores.gather(1, slot_keys) - reference_max + log_weight * LOG2
            ),
            0.0,
        )
        tail_mass = torch.where(log_weight > 0, sampled, 0.0).sum(-1)
        sample_mass = correction.sample_mass[rows].double()
        ratio = torch.where(sample_mass > 0, tail_mass / sample_mass, 0.0)
        numerator = (
            exact @ values[num_candidates:]
            + torch.einsum("qs,qsd->qd", sampled, values[slot_keys])
            + ratio[:, None] * correction.value_gap[rows].double()
        )
        denominator = (
            exact.sum(-1)
            + sampled.sum(-1)
            + ratio * correction.mass_gap[rows].double()
        )
        reference = numerator / denominator[:, None]
        errors.append(
            (out[queries, head].double() - reference).norm(dim=-1)
            / reference.norm(dim=-1)
        )
    errors = torch.cat(errors)
    assert (
        float(errors.median()) < MEDIAN_TOLERANCE
        and float(errors.quantile(0.99)) < P99_TOLERANCE
    )


@pytest.mark.cuda
@pytest.mark.parametrize("views", [1, 2, 16])
def test_full_budget_equals_dense(views: int) -> None:
    """With a budget of all candidate keys every key is certain, so attend() is
    dense attention."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer(views=views)
    plan = kernels.make_plan(
        q,
        k,
        v,
        100.0 * num_tokens / num_candidates,
        num_candidates,
        make_generator(),
    )
    out = kernels.attend(q, k, v, plan, 0, num_candidates, num_tokens)
    errors = compute_relative_errors(out, compute_dense_attention(q, k, v))
    assert (
        float(errors.median()) < MEDIAN_TOLERANCE
        and float(errors.max()) < P99_TOLERANCE
    )


@pytest.mark.cuda
@pytest.mark.parametrize("views", [1, 2, 8])
def test_tiny_inputs(views: int) -> None:
    """Inputs of a few views: at least one cluster, MIN_BUDGET keys, a sampled
    key in every row, finite outputs."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer(
        views=views, view_tokens=337, queries_per_token=1.0
    )
    budget_percent = 1.0 * num_tokens / num_candidates
    plan = kernels.make_plan(
        q, k, v, budget_percent, num_candidates, make_generator()
    )
    out = kernels.attend(q, k, v, plan, 0, num_candidates, num_tokens)
    assert (
        kernels.make_layout(
            k, plan.num_clusters, budget_percent, num_candidates
        ).budget
        >= kernels.MIN_BUDGET
    )
    assert plan.num_clusters >= 1 and int(plan.key_count.min()) > 0
    assert int((plan.log_weight > float("-inf")).sum(-1).min()) > 0
    assert bool(torch.isfinite(out).all())


@pytest.mark.cuda
def test_chunked_attend_is_bitwise_identical() -> None:
    """Attending the queries chunk by chunk with one plan gives bitwise the
    output of one call."""
    skip_without_cuda()
    q, k, v, num_candidates, num_tokens = make_layer(views=64)
    plan = kernels.make_plan(
        q,
        k,
        v,
        1.0 * num_tokens / num_candidates,
        num_candidates,
        make_generator(),
    )
    whole = kernels.attend(q, k, v, plan, 0, num_candidates, num_tokens)
    chunk = q.shape[1] // 3 + 1
    pieces = [
        kernels.attend(
            q[:, start : start + chunk],
            k,
            v,
            plan,
            start,
            num_candidates,
            num_tokens,
        )
        for start in range(0, q.shape[1], chunk)
    ]
    assert torch.equal(whole, torch.cat(pieces))
