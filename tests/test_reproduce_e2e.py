"""Full end-to-end integration test for python -m spend_it_right.reproduce."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from spend_it_right.config import get_rate_card_band
from spend_it_right.reproduce import run_reproduce


def test_full_reproduce_pipeline_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    collection_date = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)
    start = collection_date - timedelta(days=520)

    raw_dir = tmp_path / "raw"
    art_dir = tmp_path / "artifacts"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create 65 creators across all 5 rate card bands
    follower_tiers = [7_000, 25_000, 95_000, 420_000, 1_300_000]
    creators_rows = []
    posts_rows = []

    topics_vocab = [
        "budget gaming headset #gaming #headset",
        "mechanical keyboard review #keyboard #tech",
        "budget gpu benchmark #gpu #pcbuild",
        "wireless gaming mouse #mouse #gaming",
        "144hz monitor review #monitor #tech",
        "valorant fps guide #valorant #gaming",
        "budget pc laptop #laptop #reviews",
        "streaming mic audio #mic #streaming",
        "handheld gaming console #console #gaming",
        "indie pc game review #pcgaming #review",
        "ssd storage upgrade #hardware #pc",
        "desk setup peripherals #setup #tech",
    ]

    for c_idx in range(65):
        cid = f"UC_TEST_{c_idx:03d}"
        subs = follower_tiers[c_idx % len(follower_tiers)] + c_idx * 17
        band, price = get_rate_card_band(subs)
        creators_rows.append(
            {
                "creator_id": cid,
                "creator_name": f"Creator_{c_idx:03d}",
                "follower_count": subs,
                "band_name": band,
                "price_per_post_inr": price,
                "uploads_playlist_id": f"UU_{c_idx:03d}",
                "channel_video_count": 70,
            }
        )
        base_views = max(2_000.0, subs * 0.25)
        for p in range(70):
            pub = start + timedelta(days=p * 7)
            if pub >= collection_date - timedelta(days=31):
                continue
            title = topics_vocab[(p + c_idx) % len(topics_vocab)]
            views = int(max(300, base_views * (1.0 + 0.12 * np.cos(p / 3.0) + rng.normal(0, 0.08))))
            posts_rows.append(
                {
                    "post_id": f"{cid}_v{p}",
                    "creator_id": cid,
                    "published_at": pub.isoformat(),
                    "title": title,
                    "description": f"Detailed review of {title}",
                    "tags": "gaming|technology reviews|headset",
                    "duration_sec": 480 if p % 2 == 0 else 45,
                    "views": views,
                    "likes": int(views * 0.04),
                    "comments": int(views * 0.005),
                }
            )

    pd.DataFrame(creators_rows).to_parquet(raw_dir / "creators.parquet", index=False)
    pd.DataFrame(posts_rows).to_parquet(raw_dir / "posts.parquet", index=False)
    (raw_dir / "collection_manifest.json").write_text(
        json.dumps(
            {
                "source": "Synthetic integration test",
                "collection_date_utc": collection_date.isoformat(),
                "single_snapshot": True,
            }
        ),
        encoding="utf-8",
    )

    bundle = run_reproduce(raw_dir=raw_dir, artifacts_dir=art_dir, seed=2027)
    assert (art_dir / "frozen_eval_bundle.json").exists()
    assert (art_dir / "runtime_state.pkl").exists()
    assert "seen_vs_usual" in bundle["influencer_intel"]
    assert "unseen_3post" in bundle["influencer_intel"]
    assert bundle["campaign_auditor"]["auditor_avg_caught_out_of_10"] >= 6.0
    assert len(bundle["spending_plan"]["per_date"]) == 5
    assert "corrupted_20pct_test" in bundle["spending_plan"]
