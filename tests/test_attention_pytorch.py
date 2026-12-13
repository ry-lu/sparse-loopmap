"""The PyTorch attention (``sparse_loopmap/attention_pytorch.py``)
against the Triton path (``sparse_loopmap/kernels.py``) and dense
attention, on a synthetic view-major layer of 16 views of 256 tokens, four
64-dimensional heads, whose first token per view is the camera token, attended
exactly, and the register and image tokens are sampled.

The reference draws its own random clusters and samples (it does not replay
the Triton path's draws), so the two are compared on what must agree, not draw
by draw:
- test_reference_matches_dense_like_triton_path: at a 10 % budget, over NUM_SEEDS
  seeds, the mean median and mean 99th percentile of the reference's
  per-query relative error to float32 dense attention are within
  ERROR_RATIO_TOLERANCE of the Triton path's, and every reference plan's sum pi
  lands on the budget (relative deviation of every row below
  BUDGET_OVERSHOOT, median above -BUDGET_MEDIAN_DEFICIT).
- test_reference_attention_on_triton_plan: the Triton path's own plan (clusters,
  sampled keys, weights 1 / pi and ratio correction) fed through the
  reference's attention and correction step gives the Triton output within bf16
  tolerance (median relative error below MEDIAN_TOLERANCE, 99th percentile
  below P99_TOLERANCE).

Every test is marked `cuda` and skipped without CUDA.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as functional

from sparse_loopmap import attention_pytorch, kernels

DEVICE = "cuda"  # the Triton kernels run on CUDA
SEED = 31  # seed of the planner generators
# both paths plan with seeds SEED, SEED + 1, ..., and errors are averaged
NUM_SEEDS = 4
HEADS, VIEWS, VIEW_TOKENS, HEAD_DIM = 4, 16, 256, 64
EXACT_PER_VIEW = 1  # the camera token of each view
# percent of all tokens each query reads (at 1 % both errors exceed 100 %)
BUDGET_PERCENT = 10.0
# key template spread, query sharpening of the template, noise per copy
TEMPLATE_SCALE, QUERY_SCALE, NOISE_SCALE = 1.2, 1.5, 0.5
# both paths sample at random: the reference may be this much worse than Triton
ERROR_RATIO_TOLERANCE = 1.1
# float64 water-filling lands at or just below K
BUDGET_OVERSHOOT, BUDGET_MEDIAN_DEFICIT = 1e-6, 5e-3
# bf16 scores and probabilities in Triton vs float64 in the reference
MEDIAN_TOLERANCE, P99_TOLERANCE = 4e-3, 2e-2
PERCENTILE = 0.99  # tail of the per-query errors


def skip_without_cuda() -> None:
    """Skip the calling test when no CUDA GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("the Triton kernels need a CUDA GPU")


def make_generator(seed: int = SEED) -> torch.Generator:
    """A CUDA generator with a fixed seed."""
    return torch.Generator(device=DEVICE).manual_seed(seed)


def make_layer() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Queries, and keys and values ordered candidates first, camera tokens
    last, as the patch orders them, and the candidate count."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    template = TEMPLATE_SCALE * torch.randn(
        HEADS, VIEW_TOKENS, HEAD_DIM, device=DEVICE, generator=generator
    )
    num_tokens = VIEWS * VIEW_TOKENS
    shape = (HEADS, num_tokens, HEAD_DIM)
    q, k, v = (
        torch.randn(shape, device=DEVICE, generator=generator) for _ in range(3)
    )
    k = template.repeat(1, VIEWS, 1) + NOISE_SCALE * k
    q = QUERY_SCALE * template.repeat(1, VIEWS, 1) + NOISE_SCALE * q
    is_exact = torch.arange(num_tokens) % VIEW_TOKENS < EXACT_PER_VIEW
    order = torch.cat([(~is_exact).nonzero(), is_exact.nonzero()])[:, 0]
    k, v = k[:, order.to(DEVICE)], v[:, order.to(DEVICE)]
    q, k, v = (tensor.to(torch.bfloat16).contiguous() for tensor in (q, k, v))
    return q, k, v, int((~is_exact).sum())


def budget_percent_of_candidates(num_candidates: int) -> float:
    """The budget in percent of the candidates, counting all tokens."""
    return BUDGET_PERCENT * VIEWS * VIEW_TOKENS / num_candidates


def relative_errors(
    estimate: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Per-query relative L2 error of [N, H, D] outputs."""
    difference = (estimate.float() - reference.float()).norm(dim=-1)
    return difference / reference.float().norm(dim=-1)


def upper_percentile(errors: torch.Tensor) -> torch.Tensor:
    """The PERCENTILE quantile of per-query errors."""
    return errors.quantile(PERCENTILE)


def reference_plan_from_triton(
    plan: kernels.Plan, num_heads: int, num_candidates: int
) -> attention_pytorch.ReferencePlan:
    """The Triton path's slot lists as the reference's dense per-key plan."""
    rows = num_heads * plan.num_clusters
    is_sampled = torch.zeros(rows, num_candidates, device=DEVICE, dtype=bool)
    probabilities = torch.ones(rows, num_candidates, device=DEVICE).double()
    row, slot = (plan.log_weight > float("-inf")).nonzero(as_tuple=True)
    key = plan.key_index[row, slot].long()
    is_sampled[row, key] = True
    # log_weight holds -log2 pi
    probabilities[row, key] = torch.exp2(-plan.log_weight[row, slot]).double()
    correction = plan.correction
    return attention_pytorch.ReferencePlan(
        plan.assignment.long(),
        is_sampled.view(num_heads, plan.num_clusters, -1),
        probabilities.view(num_heads, plan.num_clusters, -1),
        correction.mass_gap.view(num_heads, -1),
        correction.value_gap.view(num_heads, plan.num_clusters, -1),
        correction.sample_mass.view(num_heads, -1),
    )


def run_triton_path(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_candidates: int,
    seed: int = SEED,
) -> tuple[kernels.Plan, torch.Tensor]:
    """The Triton plan and output at the test budget."""
    plan = kernels.make_plan(
        q,
        k,
        v,
        budget_percent_of_candidates(num_candidates),
        num_candidates,
        make_generator(seed),
    )
    return plan, kernels.attend(q, k, v, plan, 0, num_candidates, k.shape[1])


@pytest.mark.cuda
def test_reference_matches_dense_like_triton_path() -> None:
    """The reference's error to dense attention matches the Triton path's, and
    its sum pi lands on the budget."""
    skip_without_cuda()
    q, k, v, num_candidates = make_layer()
    budget_percent = budget_percent_of_candidates(num_candidates)
    budget = round(budget_percent / attention_pytorch.PERCENT * num_candidates)
    dense = functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float()
    ).transpose(0, 1)
    triton_statistics, reference_statistics = [], []
    for seed in range(SEED, SEED + NUM_SEEDS):
        _, triton_out = run_triton_path(q, k, v, num_candidates, seed)
        reference_plan = attention_pytorch.plan_sparse_attention(
            q, k, v, budget_percent, num_candidates, make_generator(seed)
        )
        reference = attention_pytorch.attend_with_plan(
            q, k, v, reference_plan, num_candidates
        )
        for estimate, statistics in (
            (triton_out, triton_statistics),
            (reference, reference_statistics),
        ):
            errors = relative_errors(estimate, dense)
            statistics.append(
                [float(errors.median()), float(upper_percentile(errors))]
            )
        deviation = reference_plan.probabilities.sum(-1) / budget - 1
        assert float(deviation.max()) < BUDGET_OVERSHOOT, float(deviation.max())
        assert float(-deviation.median()) < BUDGET_MEDIAN_DEFICIT
    # mean over seeds of the median and the 99th percentile
    triton_mean = torch.tensor(triton_statistics).mean(0)
    reference_mean = torch.tensor(reference_statistics).mean(0)
    assert bool((reference_mean < ERROR_RATIO_TOLERANCE * triton_mean).all()), (
        reference_mean.tolist(),
        triton_mean.tolist(),
    )


@pytest.mark.cuda
def test_reference_attention_on_triton_plan() -> None:
    """On the Triton path's own plan, the reference attention and correction
    give the Triton output within bf16 tolerance."""
    skip_without_cuda()
    q, k, v, num_candidates = make_layer()
    plan, triton_out = run_triton_path(q, k, v, num_candidates)
    reference = attention_pytorch.attend_with_plan(
        q,
        k,
        v,
        reference_plan_from_triton(plan, q.shape[0], num_candidates),
        num_candidates,
    )
    errors = relative_errors(triton_out, reference)
    assert float(errors.median()) < MEDIAN_TOLERANCE, float(errors.median())
    assert float(upper_percentile(errors)) < P99_TOLERANCE, float(
        upper_percentile(errors)
    )
