"""A PyTorch version of Sparse LoopMap attention.

Per head, k-means groups the queries, and all queries of a cluster share one
sample of about K keys (the budget), planned with the cluster's centroid (its
mean query). Key j is kept with probability pi_j = min(1, c x_j), where x_j is
the centroid's attention weight on key j and c is one scale per cluster, set
so that sum_j pi_j = K. Keys with pi_j = 1 are top keys, kept exactly. The
others are coverage keys: a kept coverage key counts 1 / pi_j times, so the
softmax sums are unbiased (a Horvitz-Thompson estimate).

For the centroid this estimate's error is known exactly. Each query adds the
centroid's error, scaled by the ratio R of its own coverage mass to the
centroid's, to its softmax numerator and denominator (a ratio control
variate). Register tokens are sampled like image tokens, and only the camera
token of each frame is always attended exactly. kernels.py runs the same
method in Triton.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .kernels import (
    KMEANS_ITERATIONS,
    MAX_STEP_SCALE,
    MIN_BUDGET,
    MIN_DIVISOR,
    MIN_REMAINING_BUDGET,
    POOL_KMEANS_ITERATIONS,
    SEEDING_POOL_PER_CLUSTER,
    SUBSAMPLE_SIZE,
    count_clusters,
)

PERCENT = 100  # the budget is given in percent of the candidate keys


@dataclass
class ReferencePlan:
    """Per (head, cluster): kept keys, their pi and the centroid's error."""

    assignment: torch.Tensor  # [H, N] cluster of every query
    is_sampled: torch.Tensor  # [H, G, candidates] kept keys
    probabilities: torch.Tensor  # [H, G, candidates] pi of every key
    # the centroid's exact coverage sums minus its sampled estimate
    mass_gap: torch.Tensor  # [H, G] sum over coverage keys of (pi - kept)
    value_gap: torch.Tensor  # [H, G, D] sum over coverage keys of (pi - kept) v
    num_sampled_tail: torch.Tensor  # [H, G] number of kept coverage keys


def lloyd_step(
    points: torch.Tensor, centroids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Lloyd step of per-head k-means: the cluster of every point and the
    moved centroids. An empty cluster keeps its old centroid."""
    num_heads, num_clusters = centroids.shape[:2]
    assignment = torch.cdist(points, centroids).argmin(-1)
    centroids = centroids.clone()
    for head in range(num_heads):
        for cluster in range(num_clusters):
            members = points[head, assignment[head] == cluster]
            if len(members) > 0:
                centroids[head, cluster] = members.mean(0)
    return assignment, centroids


def cluster_queries(
    queries: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head k-means of queries [H, N, D]: D^2 seeding and cheap Lloyd
    steps on a random pool of queries, then Lloyd steps on all queries.
    Returns the cluster of every query and the centroids [H, G, D]."""
    num_heads, num_queries, _ = queries.shape
    num_clusters = count_clusters(num_queries)
    points = queries.double()
    pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_ids = torch.randperm(
        num_queries, device=queries.device, generator=generator
    )[:pool_size]
    pool = points[:, pool_ids]
    first = torch.randint(
        pool_size, (num_heads,), device=queries.device, generator=generator
    )
    centroids = pool[torch.arange(num_heads), first][:, None]
    # D^2 seeding: each new seed is a pool query drawn ~ squared distance
    for _ in range(num_clusters - 1):
        squared_distance = torch.cdist(pool, centroids).min(-1).values ** 2
        drawn = torch.multinomial(
            squared_distance.clamp_min(MIN_DIVISOR), 1, generator=generator
        )
        new_seeds = pool[torch.arange(num_heads)[:, None], drawn]
        centroids = torch.cat([centroids, new_seeds], 1)
    for _ in range(POOL_KMEANS_ITERATIONS):
        _, centroids = lloyd_step(pool, centroids)
    for _ in range(KMEANS_ITERATIONS):
        assignment, centroids = lloyd_step(points, centroids)
    return assignment, centroids


def sampling_probabilities(
    scores: torch.Tensor, budget: int, generator: torch.Generator
) -> torch.Tensor:
    """pi = min(1, c exp(score)) for scores [..., keys], with c set so that
    sum pi = budget. exp(score) is the attention weight up to the softmax
    normalizer, which folds into c. c is solved exactly on a random subsample
    of keys, then refined with one Newton step on all keys.

    On the sorted subsample: if the top t keys are capped at pi = 1, the rest
    must fill budget - t, which fixes c. The answer is the smallest t whose c
    leaves key t below the cap. Everything is in log space for stability."""
    num_keys = scores.shape[-1]
    subsample = torch.randperm(
        num_keys, device=scores.device, generator=generator
    )[:SUBSAMPLE_SIZE]
    ranked = scores[..., subsample].sort(-1, descending=True).values
    # the subsample gets its share of the budget
    subsample_budget = budget * ranked.shape[-1] / num_keys
    # every candidate number t of capped keys
    capped_counts = torch.arange(
        math.ceil(subsample_budget), device=scores.device
    )
    # log of the weight of keys ranked t and below, for every t
    suffix_mass = ranked.flip(-1).logcumsumexp(-1).flip(-1)
    log_tail_mass = suffix_mass[..., capped_counts]
    # log(1 / c) when the top t keys are capped and the rest fill the budget
    log_thresholds = log_tail_mass - torch.log(subsample_budget - capped_counts)
    # the smallest t whose c leaves key t below the cap
    is_fitting = ranked[..., capped_counts] < log_thresholds
    is_fitting[..., -1] = True
    first_fitting = is_fitting.double().argmax(-1, keepdim=True)
    log_threshold = log_thresholds.gather(-1, first_fitting)
    # Newton step on all keys: with the capped keys fixed, sum pi is linear
    # in c, so scale c until the uncapped keys fill budget - capped
    probabilities = (scores - log_threshold).exp().clamp(max=1)
    num_capped = (probabilities >= 1).sum(-1, keepdim=True)
    tail = torch.where(probabilities < 1, probabilities, 0).sum(-1, True)
    # the clamps guard against an empty remainder or a huge step
    step = (budget - num_capped).clamp_min(MIN_REMAINING_BUDGET)
    step = step / tail.clamp_min(MIN_DIVISOR)
    log_step = step.clamp_max(MAX_STEP_SCALE).log()
    return (scores - log_threshold + log_step).exp().clamp(max=1)


def systematic_sample(
    probabilities: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """One systematic sample per row of probabilities [..., keys]: keys lie
    end to end on a line, key j taking length pi_j, and every key hit by a
    point u, u + 1, ... (one uniform u) is sampled, so with probability pi_j."""
    start = torch.rand(
        (*probabilities.shape[:-1], 1),
        device=probabilities.device,
        dtype=probabilities.dtype,
        generator=generator,
    )
    segment_end = probabilities.cumsum(-1) - start
    is_hit = torch.floor(segment_end) > torch.floor(segment_end - probabilities)
    # guards the top keys against rounding of the running sum
    return is_hit | (probabilities >= 1)


def ratio_correction(
    probabilities: torch.Tensor, is_sampled: torch.Tensor, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The centroid's exact coverage error. For the centroid a coverage key
    (pi < 1) weighs pi, up to c, and a kept one counts pi / pi = 1, so exact
    minus estimated sums are sum (pi - kept) [1, v]. Also returns the number
    of kept coverage keys, the centroid's estimated coverage mass."""
    is_coverage = probabilities < 1
    gap = torch.where(is_coverage, probabilities - is_sampled.double(), 0)
    num_sampled_tail = (is_coverage & is_sampled).sum(-1).double()
    return gap.sum(-1), gap @ values.double(), num_sampled_tail


def plan_sparse_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    budget_percent: float,
    num_candidates: int,
    generator: torch.Generator,
) -> ReferencePlan:
    """Clusters, kept keys and corrections for q, k, v [H, N, D]. The first
    num_candidates keys can be sampled. The keys after them (camera tokens)
    are always attended."""
    budget = round(budget_percent / PERCENT * num_candidates)
    budget = min(num_candidates, max(MIN_BUDGET, budget))
    assignment, centroids = cluster_queries(queries, generator)
    candidate_keys = keys[:, :num_candidates].double()
    head_dim = keys.shape[-1]
    scores = centroids @ candidate_keys.transpose(1, 2) / math.sqrt(head_dim)
    probabilities = sampling_probabilities(scores, budget, generator)
    is_sampled = systematic_sample(probabilities, generator)
    mass_gap, value_gap, num_sampled_tail = ratio_correction(
        probabilities, is_sampled, values[:, :num_candidates]
    )
    return ReferencePlan(
        assignment,
        is_sampled,
        probabilities,
        mass_gap,
        value_gap,
        num_sampled_tail,
    )


def attend_with_plan(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    plan: ReferencePlan,
    num_candidates: int,
) -> torch.Tensor:
    """Attention [N, H, D] of every query over its cluster's kept keys
    (coverage keys weighted 1 / pi) and the always-attended keys, with the
    ratio correction."""
    num_heads, num_queries, head_dim = queries.shape
    out = torch.empty(num_queries, num_heads, head_dim, device=queries.device)
    special_ids = torch.arange(num_candidates, keys.shape[1]).to(keys.device)
    for head in range(num_heads):
        for cluster in range(plan.is_sampled.shape[1]):
            members = plan.assignment[head] == cluster
            sampled = plan.is_sampled[head, cluster].nonzero()[:, 0]
            pi = plan.probabilities[head, cluster, sampled].double()
            # kept keys first, then the always-attended keys
            key_ids = torch.cat([sampled, special_ids])
            query, key = queries[head, members], keys[head, key_ids]
            scores = query.double() @ key.double().T / math.sqrt(head_dim)
            weights = (scores - scores.max(-1, keepdim=True).values).exp()
            weights[:, : len(sampled)] /= pi
            # R = this query's coverage mass / the centroid's, so the query
            # adds R times the centroid's known error to both sums
            tail_mass = weights[:, : len(sampled)][:, pi < 1].sum(-1)
            centroid_mass = plan.num_sampled_tail[head, cluster]
            ratio = (tail_mass / centroid_mass.clamp_min(MIN_DIVISOR))[:, None]
            numerator = weights @ values[head, key_ids].double()
            numerator += ratio * plan.value_gap[head, cluster]
            denominator = weights.sum(-1, keepdim=True)
            denominator += ratio * plan.mass_gap[head, cluster]
            out[members, head] = (numerator / denominator).float()
    return out.to(queries.dtype)


def sparse_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    budget_percent: float,
    num_candidates: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sparse attention [N, H, D] of q, k, v [H, N, D]: each query reads about
    budget_percent of the first num_candidates keys and all later keys."""
    plan = plan_sparse_attention(
        queries, keys, values, budget_percent, num_candidates, generator
    )
    return attend_with_plan(queries, keys, values, plan, num_candidates)
