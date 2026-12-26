"""Deterministic Number Grounding Verifier: prevents LLM number hallucinations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from spend_it_right.schemas import CreatorCandidate, SpendingPlan

# Match standalone numbers including Indian/Western comma grouping, decimals, currency, or %
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:₹\s*)?\d[\d,]*(?:\.\d+)?(?:\s*%|\s*[kKmMlLbB])?(?![A-Za-z0-9_])"
)

# Policy / domain structural constants explicitly part of the problem statement
_STRUCTURAL_CONSTANTS: frozenset[float] = frozenset(
    {
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        7.0,
        10.0,
        18.0,
        28.0,
        30.0,
        35.0,
        50.0,
        56.0,
        80.0,
        100.0,
        5_000.0,
        10_000.0,
        12_000.0,
        40_000.0,
        49_999.0,
        50_000.0,
        120_000.0,
        249_999.0,
        250_000.0,
        300_000.0,
        999_999.0,
        1_000_000.0,
    }
)


@dataclass(frozen=True)
class GroundingResult:
    """Result of auditing an LLM narrative against model/planner numbers."""

    is_grounded: bool
    ungrounded_tokens: tuple[str, ...]


def _parse_numeric_token(token: str) -> float | None:
    cleaned = token.replace("₹", "").replace(",", "").replace("%", "").strip()
    if not cleaned:
        return None
    mult = 1.0
    suffix = cleaned[-1].lower()
    if suffix == "k":
        mult = 1_000.0
        cleaned = cleaned[:-1].strip()
    elif suffix == "l":
        mult = 100_000.0
        cleaned = cleaned[:-1].strip()
    elif suffix == "m":
        mult = 1_000_000.0
        cleaned = cleaned[:-1].strip()
    elif suffix == "b":
        mult = 1_000_000_000.0
        cleaned = cleaned[:-1].strip()
    try:
        return float(cleaned) * mult
    except ValueError:
        return None


def collect_grounded_values(
    plan: SpendingPlan,
    candidates: list[CreatorCandidate] | None = None,
) -> set[float]:
    """Gather every numeric figure legitimately produced by data, models, or MILP."""
    vals: set[float] = set(_STRUCTURAL_CONSTANTS)
    vals.update(
        {
            float(plan.brief.budget_inr),
            float(plan.brief.min_creators),
            float(plan.brief.max_mega_creators),
            float(plan.brief.max_posts_per_creator),
            float(plan.brief.max_creator_budget_share),
            float(plan.brief.max_creator_budget_share * 100.0),
            float(plan.brief.budget_inr * plan.brief.max_creator_budget_share),
            float(plan.risk_aversion_lambda),
            float(plan.total_spend_inr),
            float(plan.remaining_budget_inr),
            float(plan.total_expected_views),
            float(plan.total_low_views),
            float(plan.total_high_views),
            float(len(plan.allocations)),
            float(len(plan.disagreements)),
            float(plan.plan_date.year),
            float(plan.plan_date.month),
            float(plan.plan_date.day),
        }
    )
    for alloc in plan.allocations:
        vals.update(
            {
                float(alloc.posts),
                float(alloc.price_per_post_inr),
                float(alloc.total_spend_inr),
                float(alloc.expected_views),
                float(alloc.low_views),
                float(alloc.high_views),
                float(alloc.delivery_probability),
                float(alloc.delivery_probability * 100.0),
                float(alloc.auditor_risk_score),
            }
        )
    for rej in plan.rejected_candidates:
        vals.update(
            {
                float(rej.price_per_post_inr),
                float(rej.expected_views_per_post),
                float(rej.delivery_prob_1),
                float(rej.delivery_prob_1 * 100.0),
                float(rej.auditor_risk_score),
            }
        )
    for c in candidates or []:
        vals.update(
            {
                float(c.follower_count),
                float(c.price_per_post_inr),
                float(c.usual_result),
                float(c.expected_views_per_post),
                float(c.low_views_per_post),
                float(c.high_views_per_post),
                float(c.trend_score),
                float(c.auditor_risk_score),
                float(c.delivery_probs[0]),
                float(c.delivery_probs[1]),
                float(c.delivery_probs[2]),
                float(c.delivery_probs[0] * 100.0),
                float(c.delivery_probs[1] * 100.0),
                float(c.delivery_probs[2] * 100.0),
            }
        )
    return vals


def verify_grounded_numbers(
    text: str,
    plan: SpendingPlan,
    candidates: list[CreatorCandidate] | None = None,
    rel_tol: float = 0.01,
) -> GroundingResult:
    """Verify every number in an LLM reply matches grounded model/planner outputs."""
    allowed = collect_grounded_values(plan, candidates)
    ungrounded: list[str] = []

    # Remove exact creator names / brand strings so alphanumeric handles like "Tech99" don't false-trigger
    scrubbed = text
    names_to_mask = {plan.brief.brand, *plan.brief.audience_and_topics, *plan.brief.avoid}
    for a in plan.allocations:
        names_to_mask.add(a.creator_name)
    for r in plan.rejected_candidates:
        names_to_mask.add(r.creator_name)
    for c in candidates or []:
        names_to_mask.add(c.creator_name)
    for name in sorted((n for n in names_to_mask if n), key=len, reverse=True):
        scrubbed = scrubbed.replace(name, " ")

    for match in _NUMBER_TOKEN_RE.finditer(scrubbed):
        raw_tok = match.group(0).strip()
        # Skip numbered markdown list prefixes like "1." or "2)" at line starts
        start_idx = match.start()
        prefix_slice = scrubbed[max(0, start_idx - 2) : start_idx]
        after_char = scrubbed[match.end() : match.end() + 1]
        if (start_idx == 0 or "\n" in prefix_slice) and after_char in {".", ")"}:
            continue

        val = _parse_numeric_token(raw_tok)
        if val is None:
            continue
        if any(
            abs(val - ref) <= max(1e-6, rel_tol * abs(ref))
            or abs(val - round(ref)) < 1e-6
            for ref in allowed
        ):
            continue
        ungrounded.append(raw_tok)

    return GroundingResult(
        is_grounded=(len(ungrounded) == 0),
        ungrounded_tokens=tuple(ungrounded),
    )
