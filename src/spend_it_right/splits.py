"""Leakage-proof calendar splits, unseen creator isolation, and causal helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from spend_it_right.config import BANNED_MODEL_FEATURES, SplitConfig


@dataclass(frozen=True)
class SplitBoundaries:
    """Resolved UTC boundaries for train / tuning / final test splits."""

    collection_date: datetime
    end_date: datetime
    final_test_start: datetime
    tuning_start: datetime
    eval_dates: tuple[datetime, ...]
    unseen_creator_ids: frozenset[str]


def _ensure_utc_series(ts: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(ts, utc=True)
    return parsed


def _floor_midnight_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def build_split_boundaries(
    posts_df: pd.DataFrame,
    collection_date: datetime,
    cfg: SplitConfig = SplitConfig(),
) -> SplitBoundaries:
    """Compute immutable split dates and deterministic 10% unseen creators."""
    if posts_df.empty:
        raise ValueError("posts_df cannot be empty")
    if "creator_id" not in posts_df.columns or "published_at" not in posts_df.columns:
        raise ValueError("posts_df must contain creator_id and published_at columns")

    col_utc = _floor_midnight_utc(collection_date)
    if cfg.single_snapshot:
        end_date = col_utc - timedelta(days=cfg.single_snapshot_buffer_days)
    else:
        end_date = col_utc

    final_test_start = end_date - timedelta(days=cfg.test_days)
    tuning_start = final_test_start - timedelta(days=cfg.tuning_days)

    eval_dates = tuple(
        final_test_start + timedelta(days=7 * week_idx)
        for week_idx in range(cfg.trend_eval_weeks)
    )

    unique_creators = sorted(posts_df["creator_id"].astype(str).unique().tolist())
    n_unseen = max(1, int(round(len(unique_creators) * cfg.unseen_creator_fraction)))
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(unique_creators, size=n_unseen, replace=False)

    return SplitBoundaries(
        collection_date=col_utc,
        end_date=end_date,
        final_test_start=final_test_start,
        tuning_start=tuning_start,
        eval_dates=eval_dates,
        unseen_creator_ids=frozenset(str(cid) for cid in chosen),
    )


def assign_post_splits(
    posts_df: pd.DataFrame,
    bounds: SplitBoundaries,
) -> pd.DataFrame:
    """Tag every post with time_split and is_unseen_creator without mutating input."""
    df = posts_df.copy()
    df["creator_id"] = df["creator_id"].astype(str)
    df["published_at"] = _ensure_utc_series(df["published_at"])

    ts = df["published_at"]
    conditions = [
        ts < bounds.tuning_start,
        (ts >= bounds.tuning_start) & (ts < bounds.final_test_start),
        (ts >= bounds.final_test_start) & (ts < bounds.end_date),
    ]
    choices = ["train", "tuning", "final_test"]
    df["time_split"] = np.select(conditions, choices, default="post_cutoff")
    df["is_unseen_creator"] = df["creator_id"].isin(bounds.unseen_creator_ids)
    return df


def eligible_prior_posts_for_metadata(
    creator_posts: pd.DataFrame,
    pred_ts: datetime,
) -> pd.DataFrame:
    """Posts published strictly before pred_ts (captions & timestamps existed)."""
    ts = _ensure_utc_series(creator_posts["published_at"])
    pred_utc = pd.Timestamp(pred_ts).tz_convert("UTC") if pd.Timestamp(pred_ts).tzinfo else pd.Timestamp(pred_ts, tz="UTC")
    return creator_posts.loc[ts < pred_utc].sort_values("published_at")


def eligible_prior_posts_for_results(
    creator_posts: pd.DataFrame,
    pred_ts: datetime,
    single_snapshot: bool = True,
    lag_days: int = 7,
) -> pd.DataFrame:
    """Posts whose final result (e.g. views) may legally be read at pred_ts."""
    ts = _ensure_utc_series(creator_posts["published_at"])
    pred_utc = pd.Timestamp(pred_ts).tz_convert("UTC") if pd.Timestamp(pred_ts).tzinfo else pd.Timestamp(pred_ts, tz="UTC")
    if single_snapshot:
        cutoff = pred_utc - pd.Timedelta(days=lag_days)
        mask = ts <= cutoff
    else:
        mask = ts < pred_utc
    return creator_posts.loc[mask].sort_values("published_at")


def compute_usual_result(
    prior_with_results: pd.DataFrame,
    result_col: str = "views",
    window: int = 10,
) -> float | None:
    """Median of the latest 10 eligible prior posts; None if fewer than 10 exist."""
    if len(prior_with_results) < window:
        return None
    latest = prior_with_results.sort_values("published_at").tail(window)
    return float(np.median(latest[result_col].to_numpy(dtype=float)))


def compute_log_target(result: float, usual_result: float) -> float:
    """Target from Page 13: log((result + 1) / (usual_result + 1))."""
    return float(np.log((float(result) + 1.0) / (float(usual_result) + 1.0)))


def assert_no_banned_features(feature_names: list[str] | tuple[str, ...]) -> None:
    """Fail loudly if any banned feature (e.g., follower_count) enters ML inputs."""
    lowered = {f.lower(): f for f in feature_names}
    violations = [lowered[b] for b in BANNED_MODEL_FEATURES if b in lowered]
    if violations:
        raise AssertionError(
            f"Banned non-causal/snapshot feature(s) in model inputs: {violations}"
        )
