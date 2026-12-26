"""Exact Page 8 & Pages 13-16 evaluation metrics, baselines, and 1,000x creator bootstraps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapComparison:
    """95% creator-resampled bootstrap CI for baseline_mae - model_mae (>0 is a clear win)."""

    model_mae: float
    baseline_mae: float
    mean_improvement: float
    ci_low: float
    ci_high: float
    is_clear_win: bool
    n_creators: int
    n_posts: int


def bootstrap_creator_mae_comparison(
    creator_ids: np.ndarray | pd.Series,
    y_true: np.ndarray,
    y_model: np.ndarray,
    y_baseline: np.ndarray,
    n_boot: int = 1_000,
    seed: int = 2027,
) -> BootstrapComparison:
    """Resample creators (not posts) 1,000 times and compute 95% CI on MAE improvement."""
    cids = pd.Series(creator_ids).astype(str).to_numpy()
    err_model = np.abs(y_true - y_model)
    err_base = np.abs(y_true - y_baseline)

    # Group post-level errors by creator so resampling creators preserves correlation & exact weights
    df = pd.DataFrame({"cid": cids, "diff": err_base - err_model, "n": 1})
    grouped = df.groupby("cid", sort=True).agg(sum_diff=("diff", "sum"), n=("n", "sum"))
    sum_diffs = grouped["sum_diff"].to_numpy(dtype=float)
    counts = grouped["n"].to_numpy(dtype=float)
    n_creators = len(sum_diffs)
    if n_creators == 0:
        raise ValueError("Cannot bootstrap with 0 creators")

    rng = np.random.default_rng(seed)
    boot_improvements = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_creators, size=n_creators)
        boot_improvements[b] = sum_diffs[idx].sum() / max(1.0, counts[idx].sum())

    ci_low, ci_high = np.percentile(boot_improvements, [2.5, 97.5])
    model_mae = float(err_model.mean())
    baseline_mae = float(err_base.mean())
    return BootstrapComparison(
        model_mae=model_mae,
        baseline_mae=baseline_mae,
        mean_improvement=float(baseline_mae - model_mae),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        is_clear_win=bool(ci_low > 0.0),
        n_creators=n_creators,
        n_posts=len(y_true),
    )


def evaluate_prediction_ranges(
    y_true: np.ndarray,
    low_pred: np.ndarray,
    high_pred: np.ndarray,
    train_y: np.ndarray,
) -> dict[str, float | bool]:
    """Check 75%-85% coverage and narrower avg width than train [p10, p90] baseline."""
    base_low, base_high = np.percentile(train_y, [10.0, 90.0])
    base_width = float(base_high - base_low)
    inside = (y_true >= low_pred) & (y_true <= high_pred)
    coverage = float(np.mean(inside))
    mean_width = float(np.mean(high_pred - low_pred))
    base_coverage = float(np.mean((y_true >= base_low) & (y_true <= base_high)))
    return {
        "coverage": coverage,
        "mean_width": mean_width,
        "baseline_coverage": base_coverage,
        "baseline_width": base_width,
        "coverage_in_target_band": bool(0.75 <= coverage <= 0.85),
        "narrower_than_baseline": bool(mean_width < base_width),
    }


def evaluate_trend_scout(
    post_topics_df: pd.DataFrame,
    eval_dates: tuple[datetime, ...],
    predict_top10_fn: Callable[[pd.DataFrame, datetime, list[str]], list[str]],
    min_posts_8w: int = 10,
) -> dict[str, float | list[dict]]:
    """Evaluate Trend Scout top-10 hit rate in top-20% actual growers across 5 dates.

    post_topics_df must have columns: ['published_at', 'topic'] (exploded: 1 row per post-topic).
    """
    df = post_topics_df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

    model_hits: list[int] = []
    persistence_hits: list[int] = []
    random_expected: list[float] = []
    per_date: list[dict] = []

    for d in eval_dates:
        d_utc = pd.Timestamp(d).tz_convert("UTC") if pd.Timestamp(d).tzinfo else pd.Timestamp(d, tz="UTC")
        hist_8w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=56)) & (df["published_at"] < d_utc)]
        topic_counts_8w = hist_8w["topic"].value_counts()
        eligible_topics = sorted(topic_counts_8w[topic_counts_8w >= min_posts_8w].index.tolist())
        if len(eligible_topics) < 10:
            raise ValueError(f"Only {len(eligible_topics)} eligible topics on {d_utc}; need >= 10")

        prev_4w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=28)) & (df["published_at"] < d_utc)]["topic"].value_counts()
        prev_prev_4w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=56)) & (df["published_at"] < d_utc - pd.Timedelta(days=28))]["topic"].value_counts()
        next_4w = df[(df["published_at"] >= d_utc) & (df["published_at"] < d_utc + pd.Timedelta(days=28))]["topic"].value_counts()

        actual_growth: dict[str, float] = {}
        trailing_growth: dict[str, float] = {}
        for t in eligible_topics:
            c_last = int(prev_4w.get(t, 0))
            c_prev2 = int(prev_prev_4w.get(t, 0))
            c_next = int(next_4w.get(t, 0))
            actual_growth[t] = (c_next + 5.0) / (c_last + 5.0)
            trailing_growth[t] = (c_last + 5.0) / (c_prev2 + 5.0)

        n_top20 = max(1, int(np.floor(0.20 * len(eligible_topics))))
        fastest_actual = {
            t for t, _ in sorted(actual_growth.items(), key=lambda kv: kv[1], reverse=True)[:n_top20]
        }

        # Causal slice strictly < d_utc passed to predictor
        causal_df = df[df["published_at"] < d_utc]
        pred_top10 = predict_top10_fn(causal_df, d, eligible_topics)[:10]
        persist_top10 = [
            t for t, _ in sorted(trailing_growth.items(), key=lambda kv: kv[1], reverse=True)[:10]
        ]

        m_hit = len(set(pred_top10) & fastest_actual)
        p_hit = len(set(persist_top10) & fastest_actual)
        r_exp = 10.0 * (len(fastest_actual) / len(eligible_topics))

        model_hits.append(m_hit)
        persistence_hits.append(p_hit)
        random_expected.append(r_exp)
        per_date.append(
            {
                "date": d_utc.isoformat(),
                "n_eligible_topics": len(eligible_topics),
                "n_top20_cutoff": len(fastest_actual),
                "model_hits": m_hit,
                "persistence_hits": p_hit,
                "random_expected": round(r_exp, 2),
            }
        )

    return {
        "model_avg_hits": float(np.mean(model_hits)),
        "persistence_avg_hits": float(np.mean(persistence_hits)),
        "random_avg_hits": float(np.mean(random_expected)),
        "per_date": per_date,
    }


def largest_jump_baseline_scores(
    posts_df: pd.DataFrame,
    result_col: str = "views",
) -> dict[str, float]:
    """Page 14 Campaign Auditor baseline: max over consecutive pairs of min(r_{i-1}/usual, r_i/usual)."""
    scores: dict[str, float] = {}
    for cid, grp in posts_df.groupby("creator_id"):
        g = grp.sort_values("published_at")
        vals = g[result_col].to_numpy(dtype=float)
        if len(vals) < 12:
            scores[str(cid)] = 0.0
            continue
        best_jump = 0.0
        for i in range(11, len(vals)):
            # Usual result of the latest 10 posts strictly before the pair (i-1, i) or before i
            usual = float(np.median(vals[max(0, i - 11) : i - 1]))
            denom = max(usual, 1.0)
            pair_min = min(vals[i - 1] / denom, vals[i] / denom)
            if pair_min > best_jump:
                best_jump = pair_min
        scores[str(cid)] = float(best_jump)
    return scores


def generate_corrupted_auditor_draw(
    posts_df: pd.DataFrame,
    seed: int,
    n_creators: int = 50,
    result_col: str = "views",
    unrelated_donor_map: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Create one Page 14 draw: 50 random creators, 10 altered (3 burst, 3 deletion, 4 hijack)."""
    rng = np.random.default_rng(seed)
    eligible_cids = [
        str(cid) for cid, grp in posts_df.groupby("creator_id") if len(grp) >= 20
    ]
    if len(eligible_cids) < n_creators:
        raise ValueError(f"Need at least {n_creators} creators with >= 20 posts, got {len(eligible_cids)}")

    chosen_cids = rng.choice(sorted(eligible_cids), size=n_creators, replace=False).tolist()
    subset = posts_df[posts_df["creator_id"].astype(str).isin(chosen_cids)].copy()
    subset["creator_id"] = subset["creator_id"].astype(str)
    subset["published_at"] = pd.to_datetime(subset["published_at"], utc=True)

    # Pick 10 creators to alter: 3 burst, 3 gap deletion, 4 topic hijack
    altered_list = rng.choice(chosen_cids, size=10, replace=False).tolist()
    burst_cids = set(altered_list[:3])
    gap_cids = set(altered_list[3:6])
    hijack_cids = set(altered_list[6:10])
    labels: dict[str, str] = {}

    out_frames: list[pd.DataFrame] = []
    # Pool of donor creators outside the 50-creator draw for unrelated-topic hijacks
    outside_cids = [str(c) for c in posts_df["creator_id"].astype(str).unique() if c not in set(chosen_cids)]
    outside_df = posts_df[posts_df["creator_id"].astype(str).isin(outside_cids)].copy()

    for cid, grp in subset.groupby("creator_id"):
        g = grp.sort_values("published_at").copy()
        if cid in burst_cids:
            # Find a random 14-day window that has >= 2 posts and multiply results by 5
            ts = g["published_at"]
            valid_starts = []
            for idx_pos, start_dt in enumerate(ts):
                in_win = (ts >= start_dt) & (ts < start_dt + pd.Timedelta(days=14))
                if int(in_win.sum()) >= 2:
                    valid_starts.append(idx_pos)
            if valid_starts:
                pick_idx = valid_starts[int(rng.integers(0, len(valid_starts)))]
                start_dt = ts.iloc[pick_idx]
                mask = (ts >= start_dt) & (ts < start_dt + pd.Timedelta(days=14))
                g.loc[mask, result_col] = g.loc[mask, result_col] * 5
            labels[cid] = "5x_burst"
        elif cid in gap_cids:
            # Delete all posts in one continuous stretch covering 1/3 of history
            n = len(g)
            del_len = max(2, n // 3)
            max_start = max(1, n - del_len - 1)
            start_i = int(rng.integers(1, max_start + 1)) if max_start >= 1 else 0
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[start_i : start_i + del_len] = False
            g = g.iloc[keep_mask].copy()
            labels[cid] = "gap_deletion"
        elif cid in hijack_cids:
            # Replace last 5 posts with posts (titles/descriptions/tags) from an unrelated creator
            candidate_donors = (
                [d for d in unrelated_donor_map.get(cid, []) if d in outside_cids]
                if unrelated_donor_map
                else outside_cids
            )
            if not candidate_donors:
                candidate_donors = outside_cids or chosen_cids
            donor_cid = candidate_donors[int(rng.integers(0, len(candidate_donors)))]
            donor_posts = outside_df[outside_df["creator_id"].astype(str) == donor_cid].sort_values("published_at").tail(5)
            if len(donor_posts) >= 5 and len(g) >= 5:
                tail_idx = g.index[-5:]
                for col in ("title", "description", "tags"):
                    if col in g.columns and col in donor_posts.columns:
                        g.loc[tail_idx, col] = donor_posts[col].to_numpy()
            labels[cid] = "topic_hijack"
        out_frames.append(g)

    altered_df = pd.concat(out_frames, ignore_index=True)
    return altered_df, labels
