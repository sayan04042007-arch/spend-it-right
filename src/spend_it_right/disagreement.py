"""Structured conflict detection & deterministic policy options between the 3 agents."""

from __future__ import annotations

from typing import Literal

from spend_it_right.schemas import (
    CreatorCandidate,
    DisagreementOption,
    DisagreementRecord,
)


def detect_agent_conflicts(
    candidates: list[CreatorCandidate],
    auditor_risk_threshold: float = 1.8,
    low_delivery_threshold: float = 0.72,
) -> list[dict]:
    """Identify real agent disagreements among brief-fitting creators."""
    conflicts: list[dict] = []
    for c in candidates:
        if not c.fits_brief:
            continue

        high_upside = c.trend_score > 0.15 or c.expected_views_per_post > c.usual_result * 1.05
        auditor_doubt = c.auditor_flagged or c.auditor_risk_score >= auditor_risk_threshold
        rel_width = (c.high_views_per_post - c.low_views_per_post) / max(c.expected_views_per_post, 1.0)
        delivery_or_spread_risk = (c.delivery_probs[0] < low_delivery_threshold) or (rel_width > 1.6)

        if not (auditor_doubt or (high_upside and delivery_or_spread_risk)):
            continue

        agent_positions: dict[str, str] = {
            "Influencer Intel": (
                f"Expected {int(round(c.expected_views_per_post)):,} views/post "
                f"(80% range {int(round(c.low_views_per_post)):,}–{int(round(c.high_views_per_post)):,}); "
                f"delivery prob {c.delivery_probs[0]*100:.0f}% (1 post)"
            ),
            "Trend Scout": (
                f"Topic momentum score {c.trend_score:+.2f} across {', '.join(c.matched_topics[:3]) or 'brief topics'}"
            ),
            "Campaign Auditor": (
                "; ".join(c.auditor_flags)
                if c.auditor_flags
                else (
                    f"Elevated risk score {c.auditor_risk_score:.2f}"
                    if auditor_doubt
                    else "No integrity flags; variance/delivery caution noted"
                )
            ),
        }

        conflict_summary = (
            f"Trend Scout / Influencer Intel see upside on {c.creator_name}, "
            f"but Campaign Auditor flags risk ({c.auditor_risk_score:.2f})."
            if auditor_doubt
            else f"Influencer Intel projects strong upside on {c.creator_name}, "
            f"but cadence/range uncertainty is wide (delivery {c.delivery_probs[0]*100:.0f}%)."
        )

        options = [
            DisagreementOption(
                policy_id="exclude",
                description=f"Exclude {c.creator_name} completely",
                impact_summary=f"Saves ₹{c.price_per_post_inr:,}+/post and eliminates risk score {c.auditor_risk_score:.2f}",
            ),
            DisagreementOption(
                policy_id="cap_1_post",
                description=f"Cap {c.creator_name} to at most 1 post",
                impact_summary=(
                    f"Limits max spend to ₹{c.price_per_post_inr:,} with "
                    f"{c.delivery_probs[0]*100:.0f}% 1-post delivery odds"
                ),
            ),
            DisagreementOption(
                policy_id="allow_with_penalty",
                description="Allow multi-post eligibility with risk penalty",
                impact_summary="Lets MILP choose up to 3 posts only if risk-adjusted EV still beats safer peers",
            ),
        ]

        conflicts.append(
            {
                "candidate": c,
                "conflict_summary": conflict_summary,
                "agent_positions": agent_positions,
                "options": options,
                "auditor_doubt": auditor_doubt,
            }
        )
    return conflicts


def resolve_conflicts_deterministic(conflicts: list[dict]) -> list[DisagreementRecord]:
    """Deterministic fallback policy resolver (used offline & as safe fallback)."""
    records: list[DisagreementRecord] = []
    for item in conflicts:
        c: CreatorCandidate = item["candidate"]
        policy: Literal["exclude", "cap_1_post", "allow_with_penalty"]
        if item["auditor_doubt"] and c.auditor_risk_score >= 2.8:
            policy = "exclude"
            reason = (
                f"Campaign Auditor risk ({c.auditor_risk_score:.2f}) exceeds integrity threshold 2.80; "
                "excluded to protect budget."
            )
        elif item["auditor_doubt"] or c.delivery_probs[0] < 0.72:
            policy = "cap_1_post"
            reason = (
                f"Moderate uncertainty/risk ({c.auditor_risk_score:.2f}, 1-post delivery "
                f"{c.delivery_probs[0]*100:.0f}%); capped at 1 post (₹{c.price_per_post_inr:,}) to contain downside."
            )
        else:
            policy = "allow_with_penalty"
            reason = "Wide interval spread handled via risk-adjusted MILP penalty rather than hard exclusion."

        records.append(
            DisagreementRecord(
                creator_id=c.creator_id,
                creator_name=c.creator_name,
                conflict_summary=item["conflict_summary"],
                agent_positions=item["agent_positions"],
                options=item["options"],
                chosen_policy=policy,
                resolution_reason=reason,
            )
        )
    return records
