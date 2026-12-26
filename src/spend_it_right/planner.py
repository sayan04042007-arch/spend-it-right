"""Deterministic MILP budget planner, baselines, and sensitivity analysis."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from spend_it_right.config import PlannerLimits
from spend_it_right.schemas import (
    AllocationItem,
    CampaignBrief,
    CreatorCandidate,
    DisagreementRecord,
    PlanTelemetry,
    RejectedCandidate,
    SensitivityNote,
    SpendingPlan,
)


class InfeasiblePlanError(ValueError):
    """Raised when hard constraints have no mathematically valid solution."""


def _slot_metrics(
    candidate: CreatorCandidate,
    posts: int,
    risk_aversion_lambda: float,
    policy: Literal["exclude", "cap_1_post", "allow_with_penalty"] | None,
) -> tuple[float, float, float, float, float]:
    """Compute (expected, low, high, effective_delivery_prob, utility) for buying k posts."""
    probs = candidate.delivery_probs
    effective_posts = float(sum(probs[:posts]))
    mean_delivery_prob = effective_posts / float(posts)

    expected_views = effective_posts * candidate.expected_views_per_post
    low_views = effective_posts * candidate.low_views_per_post
    high_views = effective_posts * candidate.high_views_per_post

    downside = max(0.0, expected_views - low_views)
    # Apply an explicit penalty when an auditor-flagged creator is kept with penalty
    auditor_penalty = 0.0
    if policy == "allow_with_penalty":
        auditor_penalty = 0.35 * candidate.auditor_risk_score * expected_views
    elif candidate.auditor_flagged:
        auditor_penalty = 0.25 * candidate.auditor_risk_score * expected_views

    utility = (
        expected_views
        - risk_aversion_lambda * downside
        - auditor_penalty
    )
    return expected_views, low_views, high_views, mean_delivery_prob, utility


def solve_spending_plan(
    candidates: list[CreatorCandidate],
    brief: CampaignBrief,
    plan_date: datetime | None = None,
    risk_aversion_lambda: float = 0.35,
    disagreements: list[DisagreementRecord] | None = None,
    use_auditor: bool = True,
    use_trend_scout: bool = True,
) -> SpendingPlan:
    """Solve the exact discrete budget allocation via MILP."""
    t0 = time.perf_counter()
    resolved_date = plan_date or datetime.now(timezone.utc)
    limits = PlannerLimits(
        budget_inr=brief.budget_inr,
        min_creators=brief.min_creators,
        max_mega_creators=brief.max_mega_creators,
        max_posts_per_creator=brief.max_posts_per_creator,
        max_creator_budget_share=brief.max_creator_budget_share,
    )
    disagreements = disagreements or []
    policy_map: dict[str, Literal["exclude", "cap_1_post", "allow_with_penalty"]] = {
        d.creator_id: d.chosen_policy for d in disagreements
    }

    max_spend_per_creator = limits.max_spend_per_creator_inr
    rejected_pre: list[RejectedCandidate] = []
    feasible_candidates: list[tuple[CreatorCandidate, int, Literal["exclude", "cap_1_post", "allow_with_penalty"] | None]] = []

    for c in candidates:
        if not c.fits_brief:
            rejected_pre.append(
                RejectedCandidate(
                    creator_id=c.creator_id,
                    creator_name=c.creator_name,
                    band_name=c.band_name,
                    price_per_post_inr=c.price_per_post_inr,
                    expected_views_per_post=c.expected_views_per_post,
                    delivery_prob_1=c.delivery_probs[0],
                    auditor_risk_score=c.auditor_risk_score,
                    rejection_reason=f"Did not fit brief: {c.brief_fit_reason}",
                )
            )
            continue

        policy = policy_map.get(c.creator_id) if use_auditor else None
        if policy == "exclude":
            rejected_pre.append(
                RejectedCandidate(
                    creator_id=c.creator_id,
                    creator_name=c.creator_name,
                    band_name=c.band_name,
                    price_per_post_inr=c.price_per_post_inr,
                    expected_views_per_post=c.expected_views_per_post,
                    delivery_prob_1=c.delivery_probs[0],
                    auditor_risk_score=c.auditor_risk_score,
                    rejection_reason="Excluded by Disagreement Arbiter after Campaign Auditor risk flags",
                )
            )
            continue

        max_by_share = int(math.floor((max_spend_per_creator + 1e-9) / c.price_per_post_inr))
        max_k = min(limits.max_posts_per_creator, max_by_share)
        if policy == "cap_1_post":
            max_k = min(max_k, 1)

        if max_k < 1:
            rejected_pre.append(
                RejectedCandidate(
                    creator_id=c.creator_id,
                    creator_name=c.creator_name,
                    band_name=c.band_name,
                    price_per_post_inr=c.price_per_post_inr,
                    expected_views_per_post=c.expected_views_per_post,
                    delivery_prob_1=c.delivery_probs[0],
                    auditor_risk_score=c.auditor_risk_score,
                    rejection_reason=(
                        f"1 post (₹{c.price_per_post_inr:,}) exceeds per-creator cap "
                        f"of ₹{int(max_spend_per_creator):,} ({int(limits.max_creator_budget_share * 100)}% of budget)"
                    ),
                )
            )
            continue

        feasible_candidates.append((c, max_k, policy))

    if len(feasible_candidates) < limits.min_creators:
        raise InfeasiblePlanError(
            f"Only {len(feasible_candidates)} eligible creators fit within the per-creator cap, "
            f"fewer than the minimum required {limits.min_creators} creators."
        )

    non_mega_count = sum(1 for c, _, _ in feasible_candidates if not c.is_mega)
    min_non_mega_needed = max(0, limits.min_creators - limits.max_mega_creators)
    if non_mega_count < min_non_mega_needed:
        raise InfeasiblePlanError(
            f"Need at least {min_non_mega_needed} non-mega creators to satisfy min_creators={limits.min_creators} "
            f"with max_mega_creators={limits.max_mega_creators}."
        )

    # Check minimum cost to hire min_creators
    cheapest_prices = sorted(c.price_per_post_inr for c, _, _ in feasible_candidates)
    if sum(cheapest_prices[: limits.min_creators]) > limits.budget_inr:
        raise InfeasiblePlanError(
            f"Minimum {limits.min_creators} creators costs at least ₹{sum(cheapest_prices[: limits.min_creators]):,}, "
            f"which exceeds budget ₹{limits.budget_inr:,}."
        )

    # Build binary MILP variables: (creator_idx, k)
    var_meta: list[tuple[int, int, float, float, float, float, float]] = []
    # Each entry: (cand_idx, k, exp_v, low_v, high_v, deliv_p, utility)
    for idx, (c, max_k, policy) in enumerate(feasible_candidates):
        # Optionally strip Trend Scout uplift if ablation disables Trend Scout
        c_eff = c
        if not use_trend_scout and c.trend_score != 0.0:
            c_eff = c.model_copy(update={"trend_score": 0.0})
        for k in range(1, max_k + 1):
            exp_v, low_v, high_v, deliv_p, util = _slot_metrics(
                c_eff, k, risk_aversion_lambda, policy
            )
            # Tiny deterministic tie-breaker preferring fuller budget usage on exact ties
            util_tie = util + 1e-6 * (k * c.price_per_post_inr)
            var_meta.append((idx, k, exp_v, low_v, high_v, deliv_p, util_tie))

    n_vars = len(var_meta)
    n_cands = len(feasible_candidates)
    obj = np.array([-item[6] for item in var_meta], dtype=float)
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1) At most one k per creator
    for idx in range(n_cands):
        row = np.zeros(n_vars, dtype=float)
        for v_i, (c_idx, *_rest) in enumerate(var_meta):
            if c_idx == idx:
                row[v_i] = 1.0
        rows.append(row)
        lbs.append(0.0)
        ubs.append(1.0)

    # 2) Total budget <= limits.budget_inr
    budget_row = np.array(
        [k * feasible_candidates[c_idx][0].price_per_post_inr for c_idx, k, *_ in var_meta],
        dtype=float,
    )
    rows.append(budget_row)
    lbs.append(0.0)
    ubs.append(float(limits.budget_inr))

    # 3) Min creators >= limits.min_creators
    count_row = np.ones(n_vars, dtype=float)
    rows.append(count_row)
    lbs.append(float(limits.min_creators))
    ubs.append(float(n_cands))

    # 4) Max mega creators <= limits.max_mega_creators
    mega_row = np.array(
        [1.0 if feasible_candidates[c_idx][0].is_mega else 0.0 for c_idx, *_ in var_meta],
        dtype=float,
    )
    rows.append(mega_row)
    lbs.append(0.0)
    ubs.append(float(limits.max_mega_creators))

    constraints = LinearConstraint(np.vstack(rows), lb=np.array(lbs), ub=np.array(ubs))
    res = milp(c=obj, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success or res.x is None:
        raise InfeasiblePlanError(
            f"Budget allocation infeasible under current limits (solver status: {res.message})."
        )

    chosen_by_cand: dict[int, tuple[int, float, float, float, float]] = {}
    for v_i, val in enumerate(res.x):
        if val > 0.5:
            c_idx, k, exp_v, low_v, high_v, deliv_p, _ = var_meta[v_i]
            chosen_by_cand[c_idx] = (k, exp_v, low_v, high_v, deliv_p)

    allocations: list[AllocationItem] = []
    rejected_pool: list[RejectedCandidate] = list(rejected_pre)
    total_spend = 0
    total_exp = 0.0
    total_low = 0.0
    total_high = 0.0
    chosen_mega_count = 0

    for idx, (c, max_k, policy) in enumerate(feasible_candidates):
        if idx in chosen_by_cand:
            k, exp_v, low_v, high_v, deliv_p = chosen_by_cand[idx]
            spend = k * c.price_per_post_inr
            total_spend += spend
            total_exp += exp_v
            total_low += low_v
            total_high += high_v
            if c.is_mega:
                chosen_mega_count += 1

            reasons = [
                f"Expected {int(round(c.expected_views_per_post)):,} views/post vs usual {int(round(c.usual_result)):,}",
                f"28-day delivery probability for {k} post(s): {deliv_p * 100:.0f}%",
            ]
            if c.trend_score > 0 and c.matched_topics:
                reasons.append(
                    f"Aligned with growing topics ({', '.join(c.matched_topics[:3])})"
                )
            if policy == "cap_1_post":
                reasons.append("Capped at 1 post per Disagreement Arbiter ruling")
            elif policy == "allow_with_penalty":
                reasons.append("Allowed with uncertainty penalty after Campaign Auditor review")

            allocations.append(
                AllocationItem(
                    creator_id=c.creator_id,
                    creator_name=c.creator_name,
                    band_name=c.band_name,
                    is_mega=c.is_mega,
                    posts=k,
                    price_per_post_inr=c.price_per_post_inr,
                    total_spend_inr=spend,
                    expected_views=exp_v,
                    low_views=low_v,
                    high_views=high_v,
                    delivery_probability=deliv_p,
                    auditor_risk_score=c.auditor_risk_score,
                    matched_topics=c.matched_topics,
                    reasons=reasons,
                )
            )
        else:
            # Classify exact rejection reason for non-selected feasible candidates
            if c.is_mega and chosen_mega_count >= limits.max_mega_creators:
                reason = f"Mega-creator limit reached (max {limits.max_mega_creators} creators ≥1M followers)"
            elif c.price_per_post_inr > (limits.budget_inr - total_spend):
                reason = (
                    f"Outranked on risk-adjusted views per rupee; ₹{c.price_per_post_inr:,}/post "
                    f"exceeds remaining budget after higher-efficiency picks"
                )
            else:
                reason = "Outranked on risk-adjusted expected views per rupee under current budget"

            rejected_pool.append(
                RejectedCandidate(
                    creator_id=c.creator_id,
                    creator_name=c.creator_name,
                    band_name=c.band_name,
                    price_per_post_inr=c.price_per_post_inr,
                    expected_views_per_post=c.expected_views_per_post,
                    delivery_prob_1=c.delivery_probs[0],
                    auditor_risk_score=c.auditor_risk_score,
                    rejection_reason=reason,
                )
            )

    allocations.sort(key=lambda a: a.total_spend_inr, reverse=True)
    rejected_pool.sort(key=lambda r: r.expected_views_per_post, reverse=True)

    # Sensitivity notes ("what new information would change the plan")
    sensitivity: list[SensitivityNote] = []
    remaining = limits.budget_inr - total_spend
    if disagreements:
        sensitivity.append(
            SensitivityNote(
                trigger="Campaign Auditor clearance",
                detail=(
                    f"Clearing {len(disagreements)} flagged/disputed creator(s) with authentic audit proof "
                    "would restore them to full post eligibility."
                ),
            )
        )
    lowest_deliv = min(allocations, key=lambda a: a.delivery_probability)
    if lowest_deliv.delivery_probability < 0.85:
        sensitivity.append(
            SensitivityNote(
                trigger=f"Confirmed posting schedule from {lowest_deliv.creator_name}",
                detail=(
                    f"Currently discounted for {lowest_deliv.delivery_probability * 100:.0f}% 28-day delivery odds; "
                    "contractual schedule confirmation raises effective expected return."
                ),
            )
        )
    top_rejected_affordable = next(
        (r for r in rejected_pool if r.price_per_post_inr > remaining), None
    )
    if top_rejected_affordable is not None:
        needed = top_rejected_affordable.price_per_post_inr - remaining
        sensitivity.append(
            SensitivityNote(
                trigger=f"Budget increase of ₹{needed:,}",
                detail=(
                    f"Adds enough headroom to consider {top_rejected_affordable.creator_name} "
                    f"(₹{top_rejected_affordable.price_per_post_inr:,}/post)."
                ),
            )
        )
    if not sensitivity:
        sensitivity.append(
            SensitivityNote(
                trigger="Shift in risk-aversion slider or brief topic priorities",
                detail="Higher risk aversion shifts spend toward creators with narrower 80% prediction ranges.",
            )
        )

    solver_ms = (time.perf_counter() - t0) * 1000.0
    return SpendingPlan(
        plan_date=resolved_date,
        brief=brief,
        risk_aversion_lambda=risk_aversion_lambda,
        total_spend_inr=total_spend,
        remaining_budget_inr=remaining,
        total_expected_views=total_exp,
        total_low_views=total_low,
        total_high_views=total_high,
        allocations=allocations,
        rejected_candidates=rejected_pool[:10],
        disagreements=disagreements,
        what_would_change_plan=sensitivity,
        telemetry=PlanTelemetry(
            llm_model="deterministic-milp-only",
            solver_ms=round(solver_ms, 2),
            total_latency_ms=round(solver_ms, 2),
        ),
    )


def most_followed_baseline_plan(
    candidates: list[CreatorCandidate],
    brief: CampaignBrief,
) -> list[tuple[CreatorCandidate, int]]:
    """Page 15 baseline: greedy from most to least followed, pass 1 then up to 3 posts."""
    limits = PlannerLimits(
        budget_inr=brief.budget_inr,
        min_creators=brief.min_creators,
        max_mega_creators=brief.max_mega_creators,
        max_posts_per_creator=brief.max_posts_per_creator,
        max_creator_budget_share=brief.max_creator_budget_share,
    )
    eligible = sorted(
        [c for c in candidates if c.fits_brief],
        key=lambda c: c.follower_count,
        reverse=True,
    )
    counts: dict[str, int] = {c.creator_id: 0 for c in eligible}
    remaining_budget = limits.budget_inr
    mega_selected = 0
    selected_creators = 0
    max_spend = limits.max_spend_per_creator_inr

    # Precompute cheapest eligible non-mega prices to avoid stranding min_creators
    cheapest_prices = sorted(c.price_per_post_inr for c in eligible)

    def _can_add_post(c: CreatorCandidate) -> bool:
        cur_posts = counts[c.creator_id]
        if cur_posts >= limits.max_posts_per_creator:
            return False
        if c.price_per_post_inr > remaining_budget:
            return False
        if (cur_posts + 1) * c.price_per_post_inr > max_spend + 1e-9:
            return False
        if cur_posts == 0 and c.is_mega and mega_selected >= limits.max_mega_creators:
            return False
        # Ensure min_creators remains reachable after this spend
        new_selected = selected_creators + (1 if cur_posts == 0 else 0)
        still_needed = max(0, limits.min_creators - new_selected)
        if still_needed > 0:
            unpicked_prices = sorted(
                other.price_per_post_inr
                for other in eligible
                if counts[other.creator_id] == 0 and other.creator_id != c.creator_id
            )
            if len(unpicked_prices) < still_needed:
                return False
            if sum(unpicked_prices[:still_needed]) > (remaining_budget - c.price_per_post_inr):
                return False
        return True

    # Pass 1: buy 1 post each from most to least followed
    for c in eligible:
        if counts[c.creator_id] == 0 and _can_add_post(c):
            counts[c.creator_id] = 1
            remaining_budget -= c.price_per_post_inr
            selected_creators += 1
            if c.is_mega:
                mega_selected += 1

    # Additional passes if budget remains (up to max_posts_per_creator)
    while True:
        changed = False
        for c in eligible:
            if _can_add_post(c):
                if counts[c.creator_id] == 0:
                    selected_creators += 1
                    if c.is_mega:
                        mega_selected += 1
                counts[c.creator_id] += 1
                remaining_budget -= c.price_per_post_inr
                changed = True
        if not changed:
            break

    _ = cheapest_prices
    return [(c, counts[c.creator_id]) for c in eligible if counts[c.creator_id] > 0]
