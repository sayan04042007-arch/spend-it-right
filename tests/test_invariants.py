"""Automated guardrail tests enforcing Page 7, Page 12, and Page 15 invariants."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from spend_it_right.config import SplitConfig, get_rate_card_band
from spend_it_right.grounding import verify_grounded_numbers
from spend_it_right.planner import (
    InfeasiblePlanError,
    most_followed_baseline_plan,
    solve_spending_plan,
)
from spend_it_right.schemas import CampaignBrief, CreatorCandidate, DisagreementOption, DisagreementRecord
from spend_it_right.splits import (
    assert_no_banned_features,
    assign_post_splits,
    build_split_boundaries,
    compute_log_target,
    compute_usual_result,
    eligible_prior_posts_for_metadata,
    eligible_prior_posts_for_results,
)


def _make_sample_posts() -> tuple[datetime, pd.DataFrame]:
    collection_date = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
    rows = []
    start = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    for c_idx in range(20):
        cid = f"creator_{c_idx:02d}"
        for p_idx in range(55):
            pub = start + timedelta(days=p_idx * 12)
            if pub >= collection_date:
                continue
            rows.append(
                {
                    "post_id": f"{cid}_p{p_idx}",
                    "creator_id": cid,
                    "published_at": pub.isoformat(),
                    "title": f"Gaming headset review #{p_idx}",
                    "views": 1_000 + (c_idx * 100) + (p_idx * 10),
                }
            )
    return collection_date, pd.DataFrame(rows)


def _candidate(
    cid: str,
    followers: int,
    exp_views: float,
    low_views: float,
    high_views: float,
    deliv: tuple[float, float, float] = (0.95, 0.85, 0.70),
    fits_brief: bool = True,
    auditor_risk: float = 0.05,
    auditor_flagged: bool = False,
) -> CreatorCandidate:
    band, price = get_rate_card_band(followers)
    return CreatorCandidate(
        creator_id=cid,
        creator_name=f"Name_{cid}",
        follower_count=followers,
        price_per_post_inr=price,
        band_name=band,
        is_mega=followers >= 1_000_000,
        usual_result=exp_views * 0.9,
        fits_brief=fits_brief,
        brief_fit_reason="Fits gaming & tech reviews",
        expected_views_per_post=exp_views,
        low_views_per_post=low_views,
        high_views_per_post=high_views,
        delivery_probs=deliv,
        trend_score=0.4,
        matched_topics=["gaming", "headset"],
        auditor_risk_score=auditor_risk,
        auditor_flagged=auditor_flagged,
    )


def test_rate_card_exact_boundaries() -> None:
    assert get_rate_card_band(0) == ("nano", 5_000)
    assert get_rate_card_band(9_999) == ("nano", 5_000)
    assert get_rate_card_band(10_000) == ("micro", 12_000)
    assert get_rate_card_band(49_999) == ("micro", 12_000)
    assert get_rate_card_band(50_000) == ("mid", 40_000)
    assert get_rate_card_band(249_999) == ("mid", 40_000)
    assert get_rate_card_band(250_000) == ("macro", 120_000)
    assert get_rate_card_band(999_999) == ("macro", 120_000)
    assert get_rate_card_band(1_000_000) == ("mega", 300_000)
    with pytest.raises(ValueError):
        get_rate_card_band(-1)


def test_split_boundaries_and_unseen_isolation() -> None:
    collection_date, df = _make_sample_posts()
    cfg = SplitConfig(seed=2027, single_snapshot=True)
    bounds = build_split_boundaries(df, collection_date=collection_date, cfg=cfg)

    expected_end = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=30)
    assert bounds.end_date == expected_end
    assert bounds.final_test_start == expected_end - timedelta(days=56)
    assert bounds.tuning_start == expected_end - timedelta(days=112)
    assert len(bounds.eval_dates) == 5
    # Week 5 + 28 days fits exactly to end_date
    assert bounds.eval_dates[4] + timedelta(days=28) == bounds.end_date
    assert len(bounds.unseen_creator_ids) == 2  # 10% of 20 creators

    tagged = assign_post_splits(df, bounds)
    seen_creators = set(tagged.loc[~tagged["is_unseen_creator"], "creator_id"])
    unseen_creators = set(tagged.loc[tagged["is_unseen_creator"], "creator_id"])
    assert seen_creators.isdisjoint(unseen_creators)


def test_causal_7day_lag_and_usual_result() -> None:
    pred_ts = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    # 12 posts: 10 are >= 7 days before pred_ts, 2 are 3 days and 1 day before pred_ts
    posts = []
    for i in range(10):
        posts.append(
            {
                "post_id": f"old_{i}",
                "creator_id": "c1",
                "published_at": (pred_ts - timedelta(days=7 + i * 5)).isoformat(),
                "views": (i + 1) * 100,
            }
        )
    # Recent posts inside the 7-day buffer MUST NOT be used for result reading
    posts.append(
        {
            "post_id": "too_recent_1",
            "creator_id": "c1",
            "published_at": (pred_ts - timedelta(days=3)).isoformat(),
            "views": 999_999_999,
        }
    )
    posts.append(
        {
            "post_id": "future_post",
            "creator_id": "c1",
            "published_at": (pred_ts + timedelta(days=1)).isoformat(),
            "views": 888_888_888,
        }
    )
    df = pd.DataFrame(posts)
    meta_prior = eligible_prior_posts_for_metadata(df, pred_ts)
    res_prior = eligible_prior_posts_for_results(df, pred_ts, single_snapshot=True, lag_days=7)

    assert "too_recent_1" in set(meta_prior["post_id"])
    assert "future_post" not in set(meta_prior["post_id"])
    assert "too_recent_1" not in set(res_prior["post_id"])
    assert len(res_prior) == 10

    usual = compute_usual_result(res_prior)
    assert usual == pytest.approx(550.0)
    assert compute_usual_result(res_prior.iloc[:9]) is None
    assert compute_log_target(550.0, 550.0) == pytest.approx(0.0)
    assert compute_log_target(1101.0, 550.0) == pytest.approx(np.log(2.0))


def test_banned_feature_guard() -> None:
    assert_no_banned_features(["median_last_3", "days_since_last", "topic_growth"])
    with pytest.raises(AssertionError):
        assert_no_banned_features(["median_last_3", "follower_count"])


def test_milp_constraints_and_budget_cut_to_6_lakhs() -> None:
    brief_10l = CampaignBrief(
        brand="Budget gaming headset",
        goal="Launch awareness",
        audience_and_topics=["gaming", "technology reviews"],
        avoid=["violent or adult content"],
        budget_inr=1_000_000,
    )
    candidates = [
        _candidate("mega_1", 1_500_000, 350_000, 260_000, 450_000),
        _candidate("mega_2", 1_200_000, 320_000, 240_000, 400_000),
        _candidate("mega_3", 2_000_000, 310_000, 200_000, 420_000),
        _candidate("macro_1", 400_000, 180_000, 140_000, 220_000),
        _candidate("mid_1", 120_000, 75_000, 60_000, 90_000),
        _candidate("mid_2", 90_000, 70_000, 55_000, 85_000),
        _candidate("micro_1", 30_000, 30_000, 24_000, 36_000),
        _candidate("nano_1", 7_000, 14_000, 11_000, 17_000),
    ]

    plan_10l = solve_spending_plan(candidates, brief_10l, risk_aversion_lambda=0.35)
    assert plan_10l.total_spend_inr <= 1_000_000
    assert len(plan_10l.allocations) >= 4
    assert sum(1 for a in plan_10l.allocations if a.is_mega) <= 2
    for alloc in plan_10l.allocations:
        assert 1 <= alloc.posts <= 3
        assert alloc.total_spend_inr <= 350_000

    # Cut budget to ₹6,00,000 -> 35% cap is ₹2,10,000 -> zero mega creators (₹3,00,000/post) fit!
    brief_6l = brief_10l.model_copy(update={"budget_inr": 600_000})
    plan_6l = solve_spending_plan(candidates, brief_6l, risk_aversion_lambda=0.35)
    assert plan_6l.total_spend_inr <= 600_000
    assert len(plan_6l.allocations) >= 4
    assert sum(1 for a in plan_6l.allocations if a.is_mega) == 0
    for alloc in plan_6l.allocations:
        assert alloc.total_spend_inr <= 210_000

    baseline = most_followed_baseline_plan(candidates, brief_10l)
    assert sum(c.price_per_post_inr * k for c, k in baseline) <= 1_000_000
    assert len(baseline) >= 4
    assert sum(1 for c, _ in baseline if c.is_mega) <= 2


def test_risk_aversion_breaks_expected_value_ties() -> None:
    brief = CampaignBrief(
        brand="Test",
        goal="Awareness",
        budget_inr=200_000,
        min_creators=4,
        max_posts_per_creator=1,
        max_creator_budget_share=0.50,
    )
    # Two candidates with IDENTICAL cost & expected views, different uncertainty
    safe_mid = _candidate("safe", 80_000, 100_000, 92_000, 108_000, deliv=(1.0, 1.0, 1.0))
    risky_mid = _candidate("risky", 80_000, 100_000, 20_000, 190_000, deliv=(1.0, 1.0, 1.0))
    fillers = [
        _candidate(f"fill_{i}", 8_000, 5_000, 4_000, 6_000, deliv=(1.0, 1.0, 1.0))
        for i in range(3)
    ]
    # Budget 200k allows 3 fillers (15k) + 1 mid (40k) + another? Wait: budget=55k forces picking ONLY ONE mid!
    tight_brief = brief.model_copy(update={"budget_inr": 55_000, "max_creator_budget_share": 0.80})
    plan = solve_spending_plan([safe_mid, risky_mid, *fillers], tight_brief, risk_aversion_lambda=0.40)
    chosen_ids = {a.creator_id for a in plan.allocations}
    assert "safe" in chosen_ids
    assert "risky" not in chosen_ids


def test_disagreement_cap_and_infeasible_budget() -> None:
    brief = CampaignBrief(brand="Test", goal="Awareness", budget_inr=500_000)
    candidates = [
        _candidate("c1", 60_000, 120_000, 100_000, 140_000, auditor_flagged=True, auditor_risk=0.75),
        _candidate("c2", 60_000, 90_000, 75_000, 105_000),
        _candidate("c3", 60_000, 85_000, 70_000, 100_000),
        _candidate("c4", 60_000, 80_000, 65_000, 95_000),
    ]
    disagreements = [
        DisagreementRecord(
            creator_id="c1",
            creator_name="Name_c1",
            conflict_summary="High topic score vs auditor warning",
            agent_positions={"Trend Scout": "Positive", "Campaign Auditor": "Flagged"},
            options=[
                DisagreementOption(
                    policy_id="cap_1_post",
                    description="Cap at 1 post",
                    impact_summary="Limits max exposure",
                )
            ],
            chosen_policy="cap_1_post",
            resolution_reason="Cap exposure while keeping upside",
        )
    ]
    plan = solve_spending_plan(candidates, brief, disagreements=disagreements)
    c1_alloc = next(a for a in plan.allocations if a.creator_id == "c1")
    assert c1_alloc.posts == 1

    impossible = brief.model_copy(update={"budget_inr": 10_000})
    with pytest.raises(InfeasiblePlanError):
        solve_spending_plan(candidates, impossible)


def test_number_grounding_verifier() -> None:
    brief = CampaignBrief(brand="Budget gaming headset", goal="Launch awareness", budget_inr=1_000_000)
    candidates = [
        _candidate(f"c{i}", 60_000, 80_000, 65_000, 95_000)
        for i in range(5)
    ]
    plan = solve_spending_plan(candidates, brief)
    first = plan.allocations[0]

    good_text = (
        f"We backed {len(plan.allocations)} creators totaling ₹{plan.total_spend_inr:,} "
        f"within the ₹10,00,000 budget, allocating {first.posts} posts to {first.creator_name} "
        f"at ₹{first.price_per_post_inr:,} per post."
    )
    assert verify_grounded_numbers(good_text, plan, candidates).is_grounded

    bad_text = (
        f"We backed {len(plan.allocations)} creators and expect a 67.5% ROI boost "
        f"with 9,12,345 guaranteed clicks."
    )
    res = verify_grounded_numbers(bad_text, plan, candidates)
    assert not res.is_grounded
    assert len(res.ungrounded_tokens) >= 2
