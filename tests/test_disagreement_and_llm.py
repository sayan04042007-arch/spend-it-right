"""Tests for disagreement detection, deterministic arbitration, and manager edit parsing."""

from __future__ import annotations

from spend_it_right.disagreement import detect_agent_conflicts, resolve_conflicts_deterministic
from spend_it_right.llm_layer import GroundedLLMService, UsageCounter, deterministic_parse_patch
from spend_it_right.planner import solve_spending_plan
from spend_it_right.schemas import CampaignBrief, CreatorCandidate


def test_disagreement_and_manager_edit_flow() -> None:
    brief = CampaignBrief(brand="Budget gaming headset", goal="Launch awareness", budget_inr=1_000_000)
    cands = [
        CreatorCandidate(
            creator_id="conflict_1",
            creator_name="HypeGamer99",
            follower_count=120_000,
            price_per_post_inr=40_000,
            band_name="mid",
            is_mega=False,
            usual_result=50_000,
            fits_brief=True,
            brief_fit_reason="Fits gaming",
            expected_views_per_post=120_000,
            low_views_per_post=80_000,
            high_views_per_post=160_000,
            delivery_probs=(0.90, 0.75, 0.55),
            trend_score=0.6,
            matched_topics=["headset", "gaming"],
            auditor_risk_score=3.1,
            auditor_flagged=True,
            auditor_flags=["Suspicious multi-post result spike (z=3.1)"],
        ),
        *[
            CreatorCandidate(
                creator_id=f"clean_{i}",
                creator_name=f"CleanCreator_{i}",
                follower_count=80_000,
                price_per_post_inr=40_000,
                band_name="mid",
                is_mega=False,
                usual_result=60_000,
                fits_brief=True,
                brief_fit_reason="Fits gaming",
                expected_views_per_post=70_000,
                low_views_per_post=58_000,
                high_views_per_post=82_000,
                delivery_probs=(0.95, 0.85, 0.75),
                trend_score=0.2,
                matched_topics=["gaming"],
                auditor_risk_score=0.2,
                auditor_flagged=False,
            )
            for i in range(5)
        ],
    ]

    conflicts = detect_agent_conflicts(cands)
    assert len(conflicts) == 1
    records = resolve_conflicts_deterministic(conflicts)
    assert records[0].chosen_policy == "exclude"

    plan = solve_spending_plan(cands, brief, disagreements=records)
    assert all(a.creator_id != "conflict_1" for a in plan.allocations)
    assert any(r.creator_id == "conflict_1" for r in plan.rejected_candidates)

    patch = deterministic_parse_patch("Cut the budget to ₹6,00,000 and max 2 posts per creator", brief)
    assert patch.budget_inr == 600_000
    assert patch.max_posts_per_creator == 2

    svc = GroundedLLMService(api_key="")
    usage = UsageCounter()
    ans = svc.answer_manager_question("Why not HypeGamer99?", plan, cands, usage)
    assert "HypeGamer99" in ans
    assert "Excluded" in ans
