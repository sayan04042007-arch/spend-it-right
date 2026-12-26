"""Strictly causal feature extraction for Influencer Intel (zero banned features)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from spend_it_right.splits import (
    assert_no_banned_features,
    compute_log_target,
    compute_usual_result,
    eligible_prior_posts_for_metadata,
    eligible_prior_posts_for_results,
)

# Explicit numerical feature order; checked by assert_no_banned_features()
NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "log_usual_result",
    "n_prior_results",
    "log_ratio_last3_vs_usual",
    "log_ratio_last5_vs_usual",
    "log_ratio_last20_vs_usual",
    "log_ratio_all_vs_usual",
    "iqr_last10_log",
    "std_last10_log",
    "slope_last10_log",
    "log_peak_vs_usual",
    "days_since_last_post",
    "posts_in_last_28d",
    "posts_in_last_56d",
    "post_hour_utc",
    "post_dayofweek",
    "is_weekend",
    "duration_sec",
    "is_short_form",
    "title_len_chars",
    "title_word_count",
    "title_has_question",
    "title_has_number",
    "title_has_caps_word",
    "caption_available",
    "trend_topic_momentum",
)


def _fast_slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    xm = x - 0.5 * (n - 1)
    ym = y - np.mean(y)
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, ym) / denom) if denom > 0 else 0.0


def _extract_from_arrays(
    ts_sec: np.ndarray,
    vals: np.ndarray,
    pred_ts: datetime,
    caption_title: str = "",
    duration_sec: float = 0.0,
    trend_topic_momentum: float = 0.0,
    single_snapshot: bool = True,
    lag_days: int = 7,
    max_history_posts: int | None = None,
) -> dict[str, Any] | None:
    """Zero-overhead causal feature extraction over pre-sorted creator arrays."""
    pred_utc = pd.Timestamp(pred_ts).tz_convert("UTC") if pd.Timestamp(pred_ts).tzinfo else pd.Timestamp(pred_ts, tz="UTC")
    pred_sec = int(pred_utc.timestamp())
    res_cutoff = pred_sec - (lag_days * 86_400) if single_snapshot else pred_sec - 1

    res_end = int(np.searchsorted(ts_sec, res_cutoff, side="right"))
    res_start = max(0, res_end - max_history_posts) if max_history_posts is not None else 0
    prior_vals = vals[res_start:res_end]

    min_needed = max_history_posts if max_history_posts is not None else 10
    if len(prior_vals) < min_needed:
        return None

    usual_result = float(np.median(prior_vals[-10:]))
    log_vals = np.log1p(np.maximum(prior_vals, 0.0))
    log_usual = float(np.log1p(max(usual_result, 0.0)))

    def _ratio_log(k: int) -> float:
        sub = prior_vals[-k:] if len(prior_vals) >= k else prior_vals
        return float(np.log((np.median(sub) + 1.0) / (usual_result + 1.0)))

    last10_log = log_vals[-10:] if len(log_vals) >= 10 else log_vals
    iqr_10 = float(np.percentile(last10_log, 75) - np.percentile(last10_log, 25)) if len(last10_log) >= 2 else 0.0
    std_10 = float(np.std(last10_log)) if len(last10_log) >= 2 else 0.0
    slope_10 = _fast_slope(last10_log)

    meta_end = int(np.searchsorted(ts_sec, pred_sec, side="left"))
    if meta_end > 0:
        meta_ts = ts_sec[:meta_end]
        days_since_last = float((pred_sec - int(meta_ts[-1])) / 86_400.0)
        posts_28d = int(meta_end - np.searchsorted(meta_ts, pred_sec - 28 * 86_400, side="left"))
        posts_56d = int(meta_end - np.searchsorted(meta_ts, pred_sec - 56 * 86_400, side="left"))
    else:
        days_since_last = 30.0
        posts_28d = 0
        posts_56d = 0

    clean_title = (caption_title or "").strip()
    caption_avail = 1.0 if clean_title else 0.0
    words = clean_title.split()
    has_caps = 1.0 if any(len(w) >= 3 and w.isupper() for w in words) else 0.0

    return {
        "usual_result": usual_result,
        "log_usual_result": log_usual,
        "n_prior_results": float(len(prior_vals)),
        "log_ratio_last3_vs_usual": _ratio_log(3),
        "log_ratio_last5_vs_usual": _ratio_log(5),
        "log_ratio_last20_vs_usual": _ratio_log(20),
        "log_ratio_all_vs_usual": float(np.log((np.median(prior_vals) + 1.0) / (usual_result + 1.0))),
        "iqr_last10_log": iqr_10,
        "std_last10_log": std_10,
        "slope_last10_log": slope_10,
        "log_peak_vs_usual": float(np.log((np.max(prior_vals) + 1.0) / (usual_result + 1.0))),
        "days_since_last_post": days_since_last,
        "posts_in_last_28d": float(posts_28d),
        "posts_in_last_56d": float(posts_56d),
        "post_hour_utc": float(pred_utc.hour),
        "post_dayofweek": float(pred_utc.day_of_week),
        "is_weekend": 1.0 if pred_utc.day_of_week >= 5 else 0.0,
        "duration_sec": float(duration_sec),
        "is_short_form": 1.0 if (0 < duration_sec <= 65) else 0.0,
        "title_len_chars": float(len(clean_title)),
        "title_word_count": float(len(words)),
        "title_has_question": 1.0 if "?" in clean_title else 0.0,
        "title_has_number": 1.0 if any(ch.isdigit() for ch in clean_title) else 0.0,
        "title_has_caps_word": has_caps,
        "caption_available": caption_avail,
        "trend_topic_momentum": float(trend_topic_momentum),
        "caption_text": clean_title,
    }


def extract_creator_post_features(
    creator_posts: pd.DataFrame,
    pred_ts: datetime,
    caption_title: str = "",
    duration_sec: float = 0.0,
    trend_topic_momentum: float = 0.0,
    single_snapshot: bool = True,
    lag_days: int = 7,
    max_history_posts: int | None = None,
    result_col: str = "views",
) -> dict[str, Any] | None:
    """Build strictly causal features at pred_ts; returns None if <10 eligible prior results."""
    assert_no_banned_features(NUMERIC_FEATURE_NAMES)
    if creator_posts.empty:
        return None
    ts_series = pd.to_datetime(creator_posts["published_at"], utc=True)
    order = np.argsort(ts_series.to_numpy(dtype="datetime64[s]").astype("int64"))
    ts_sec = ts_series.to_numpy(dtype="datetime64[s]").astype("int64")[order]
    vals = creator_posts[result_col].to_numpy(dtype=float)[order]
    return _extract_from_arrays(
        ts_sec=ts_sec,
        vals=vals,
        pred_ts=pred_ts,
        caption_title=caption_title,
        duration_sec=duration_sec,
        trend_topic_momentum=trend_topic_momentum,
        single_snapshot=single_snapshot,
        lag_days=lag_days,
        max_history_posts=max_history_posts,
    )


def build_supervised_dataset(
    tagged_posts_df: pd.DataFrame,
    single_snapshot: bool = True,
    lag_days: int = 7,
    result_col: str = "views",
    augment_train_modes: bool = False,
    seed: int = 2027,
) -> pd.DataFrame:
    """Construct causal feature table for train / tuning / final_test scoring.

    When augment_train_modes=True, creates extra training-only views (never on tuning/test!)
    simulating 3-post cold-start and caption-free Spending Plan inference.
    """
    assert_no_banned_features(NUMERIC_FEATURE_NAMES)
    rng = np.random.default_rng(seed)
    df = tagged_posts_df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

    rows: list[dict[str, Any]] = []
    for creator_id, grp in df.groupby("creator_id", sort=False):
        g = grp.sort_values("published_at").reset_index(drop=True)
        ts_sec = g["published_at"].to_numpy(dtype="datetime64[s]").astype("int64")
        vals = g[result_col].to_numpy(dtype=float)

        for row in g.itertuples(index=False):
            if row.time_split == "post_cutoff":
                continue
            feats = _extract_from_arrays(
                ts_sec=ts_sec,
                vals=vals,
                pred_ts=row.published_at,
                caption_title=getattr(row, "title", ""),
                duration_sec=float(getattr(row, "duration_sec", 0.0) or 0.0),
                trend_topic_momentum=float(getattr(row, "trend_topic_momentum", 0.0) or 0.0),
                single_snapshot=single_snapshot,
                lag_days=lag_days,
            )
            if feats is None:
                continue
            actual_val = float(getattr(row, result_col))
            target_y = compute_log_target(actual_val, feats["usual_result"])
            meta = {
                "post_id": row.post_id,
                "creator_id": str(creator_id),
                "published_at": row.published_at,
                "time_split": row.time_split,
                "is_unseen_creator": bool(row.is_unseen_creator),
                "actual_views": actual_val,
                "target_y": target_y,
            }
            feats_full = {**feats, **meta}
            rows.append(feats_full)

            # Strictly training-only mode augmentation for 3-post cold start & no-caption plan dates
            if augment_train_modes and row.time_split == "train" and not bool(row.is_unseen_creator):
                draw = float(rng.random())
                if draw < 0.20:
                    rows.append(
                        {
                            **feats_full,
                            "caption_available": 0.0,
                            "title_len_chars": 0.0,
                            "title_word_count": 0.0,
                            "title_has_question": 0.0,
                            "title_has_number": 0.0,
                            "title_has_caps_word": 0.0,
                            "caption_text": "",
                        }
                    )
                elif draw < 0.35:
                    feats_3 = _extract_from_arrays(
                        ts_sec=ts_sec,
                        vals=vals,
                        pred_ts=row.published_at,
                        caption_title=getattr(row, "title", ""),
                        duration_sec=float(getattr(row, "duration_sec", 0.0) or 0.0),
                        trend_topic_momentum=float(getattr(row, "trend_topic_momentum", 0.0) or 0.0),
                        single_snapshot=single_snapshot,
                        lag_days=lag_days,
                        max_history_posts=3,
                    )
                    if feats_3 is not None:
                        rows.append({**feats_3, **meta})
    return pd.DataFrame(rows)
