"""Central configuration, rate card rules, and leakage-guard constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Invented fixed rate card from Page 7 (inclusive lower/upper follower bounds -> INR per post)
RATE_CARD_BANDS: tuple[tuple[str, int, int | None, int], ...] = (
    ("nano", 0, 9_999, 5_000),
    ("micro", 10_000, 49_999, 12_000),
    ("mid", 50_000, 249_999, 40_000),
    ("macro", 250_000, 999_999, 120_000),
    ("mega", 1_000_000, None, 300_000),
)

MEGA_FOLLOWER_THRESHOLD = 1_000_000

# Page 12 Rule 4: follower_count may ONLY be used for the rate card and the
# most-followed baseline—NEVER as a model input feature.
BANNED_MODEL_FEATURES: frozenset[str] = frozenset(
    {
        "follower_count",
        "followers",
        "subscriber_count",
        "subscribers",
        "rate_card_price_inr",
        "is_mega_creator",
        "creator_id",
        "channel_id",
        "creator_name",
        "future_caption",
        "future_views",
    }
)


@dataclass(frozen=True)
class PlannerLimits:
    """Parameterized hard budget and allocation constraints (Page 7)."""

    budget_inr: int = 1_000_000
    min_creators: int = 4
    max_mega_creators: int = 2
    max_posts_per_creator: int = 3
    max_creator_budget_share: float = 0.35

    @property
    def max_spend_per_creator_inr(self) -> float:
        return self.budget_inr * self.max_creator_budget_share


@dataclass(frozen=True)
class SplitConfig:
    """Frozen split & evaluation constants (Page 12)."""

    seed: int = 2027
    result_metric: str = "views"
    unseen_creator_fraction: float = 0.10
    test_days: int = 56
    tuning_days: int = 56
    single_snapshot: bool = True
    single_snapshot_buffer_days: int = 30
    prior_result_lag_days: int = 7
    usual_result_window: int = 10
    trend_eval_weeks: int = 5
    min_posts_per_creator: int = 40
    min_span_days: int = 365


def get_rate_card_band(follower_count: int) -> tuple[str, int]:
    """Return (band_name, price_per_post_inr) for a creator's follower count."""
    if follower_count < 0:
        raise ValueError(f"follower_count cannot be negative, got {follower_count}")
    for band_name, low, high, price in RATE_CARD_BANDS:
        if high is None and follower_count >= low:
            return band_name, price
        if high is not None and low <= follower_count <= high:
            return band_name, price
    raise ValueError(f"Could not map follower_count={follower_count} to rate card")
