"""End-to-end synthetic verification tests for evaluation harness, features, and 3 agents."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from spend_it_right.agents.campaign_auditor import CampaignAuditor, evaluate_fixed_brief_fit
from spend_it_right.agents.influencer_intel import InfluencerIntelModel, estimate_delivery_probabilities
from spend_it_right.agents.trend_scout import (
    TrendScoutForecaster,
    build_fixed_topics_from_train,
    tag_posts_with_topics,
)
from spend_it_right.evaluation import (
    bootstrap_creator_mae_comparison,
    evaluate_prediction_ranges,
    evaluate_trend_scout,
    generate_corrupted_auditor_draw,
    largest_jump_baseline_scores,
)
from spend_it_right.features import build_supervised_dataset
from spend_it_right.splits import SplitConfig, assign_post_splits, build_split_boundaries


def _make_rich_dataset(n_creators: int = 60) -> tuple[datetime, pd.DataFrame]:
    rng = np.random.default_rng(42)
    collection_date = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)
    start = collection_date - timedelta(days=500)

    gaming_titles = [
        "Budget gaming headset mic test #headset #gaming",
        "Mechanical keyboard switch review #keyboard #tech",
        "Best budget GPU for 1080p gaming #gpu #pcbuild",
        "Valorant FPS optimization laptop guide #valorant #gaming",
        "Wireless gaming mouse latency review #mouse #gaming",
    ]
    cooking_titles = [
        "Homemade pasta carbonara recipe #cooking #italian",
        "Sourdough bread fermentation bake #baking #kitchen",
        "Quick vegan stir fry dinner #vegan #cooking",
    ]

    rows = []
    for c in range(n_creators):
        cid = f"creator_{c:03d}"
        is_cooking = c >= (n_creators - 10)
        base_views = float(rng.integers(5_000, 80_000))
        for p in range(55):
            pub = start + timedelta(days=p * 8 + int(rng.integers(0, 3)))
            if pub >= collection_date - timedelta(days=31):
                continue
            title_pool = cooking_titles if is_cooking else gaming_titles
            title = title_pool[(p + c) % len(title_pool)]
            # Mild predictable upward/mean-reversion structure
            views = int(max(500, base_views * (1.0 + 0.15 * np.sin(p / 3.0) + rng.normal(0, 0.08))))
            rows.append(
                {
                    "post_id": f"{cid}_{p}",
                    "creator_id": cid,
                    "published_at": pub.isoformat(),
                    "title": title,
                    "tags": "gaming|review" if not is_cooking else "cooking|recipe",
                    "duration_sec": 600 if p % 2 == 0 else 45,
                    "views": views,
                }
            )
    return collection_date, pd.DataFrame(rows)


def test_creator_bootstrap_and_ranges() -> None:
    cids = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10)
    y_true = np.zeros(40)
    y_model = np.full(40, 0.1)
    y_base = np.full(40, 0.5)
    comp = bootstrap_creator_mae_comparison(cids, y_true, y_model, y_base, n_boot=200, seed=7)
    assert comp.is_clear_win
    assert comp.ci_low > 0.0

    ranges = evaluate_prediction_ranges(
        y_true=np.linspace(-0.5, 0.5, 20),
        low_pred=np.full(20, -0.4),
        high_pred=np.full(20, 0.4),
        train_y=np.linspace(-1.0, 1.0, 50),
    )
    assert ranges["coverage_in_target_band"]
    assert ranges["narrower_than_baseline"]


def test_campaign_auditor_beats_jump_baseline_on_synthetic_draw() -> None:
    _, df = _make_rich_dataset(n_creators=60)
    # Build unrelated donor map: gaming creators get cooking donors and vice versa
    gaming_cids = [f"creator_{i:03d}" for i in range(50)]
    cooking_cids = [f"creator_{i:03d}" for i in range(50, 60)]
    donor_map = {c: cooking_cids for c in gaming_cids}
    donor_map.update({c: gaming_cids for c in cooking_cids})

    altered_df, labels = generate_corrupted_auditor_draw(
        df, seed=123, n_creators=50, unrelated_donor_map=donor_map
    )
    assert len(labels) == 10

    auditor = CampaignAuditor()
    flagged = {r.creator_id for r in auditor.rank_least_trusted(altered_df, top_k=10)}
    auditor_caught = len(flagged & set(labels.keys()))

    jump_scores = largest_jump_baseline_scores(altered_df)
    jump_top10 = {cid for cid, _ in sorted(jump_scores.items(), key=lambda kv: kv[1], reverse=True)[:10]}
    jump_caught = len(jump_top10 & set(labels.keys()))

    assert auditor_caught >= 7
    assert auditor_caught > jump_caught


def test_influencer_intel_and_trend_scout_end_to_end() -> None:
    col_date, df = _make_rich_dataset(n_creators=60)
    bounds = build_split_boundaries(df, col_date, SplitConfig(seed=2027, single_snapshot=True))
    tagged = assign_post_splits(df, bounds)

    # Brief fit test
    sample_gaming = tagged[tagged["creator_id"] == "creator_000"]
    ok, _, matched = evaluate_fixed_brief_fit(sample_gaming, ["gaming", "headset"], ["violent"])
    assert ok and len(matched) >= 1

    # Delivery prob test
    p1, p2, p3 = estimate_delivery_probabilities(sample_gaming, bounds.eval_dates[0])
    assert 0.0 <= p3 <= p2 <= p1 <= 1.0

    # Supervised dataset + Influencer Intel fit
    sup = build_supervised_dataset(tagged, single_snapshot=True, lag_days=7)
    train_df = sup[(sup["time_split"] == "train") & (~sup["is_unseen_creator"])]
    tuning_df = sup[(sup["time_split"] == "tuning") & (~sup["is_unseen_creator"])]
    test_seen = sup[(sup["time_split"] == "final_test") & (~sup["is_unseen_creator"])]

    model = InfluencerIntelModel(seed=2027)
    cal_stats = model.fit(train_df, tuning_df)
    assert cal_stats["tuning_mae"] >= 0.0
    med, low, high = model.predict_batch(test_seen)
    assert np.all(low <= med) and np.all(med <= high)

    # Topic discovery and Trend Scout fit strictly on seen creators before final test
    seen_tagged = tagged[~tagged["is_unseen_creator"]]
    train_posts = seen_tagged[seen_tagged["time_split"] == "train"]
    topics = build_fixed_topics_from_train(train_posts, n_topics=25, min_doc_freq=5)
    assert len(topics) >= 10
    pt_seen_df = tag_posts_with_topics(seen_tagged, topics)
    ts_model = TrendScoutForecaster(seed=2027)
    n_panel = ts_model.fit(
        pt_seen_df[pd.to_datetime(pt_seen_df["published_at"], utc=True) < bounds.final_test_start],
        bounds.final_test_start,
        min_posts_8w=5,
    )
    assert n_panel > 0
    pt_all_df = tag_posts_with_topics(tagged, topics)
    res = evaluate_trend_scout(pt_all_df, bounds.eval_dates, ts_model.predict_top10, min_posts_8w=5)
    assert "model_avg_hits" in res
