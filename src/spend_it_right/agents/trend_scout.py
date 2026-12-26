"""Agent 2 (Trend Scout): Fixed-lexicon topic extraction & weekly panel growth forecaster."""

from __future__ import annotations

import re
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


_HASHTAG_RE = re.compile(r"#([a-zA-Z0-9_]{3,32})")


def build_fixed_topics_from_train(
    train_posts_df: pd.DataFrame,
    n_topics: int = 100,
    min_doc_freq: int = 20,
) -> list[str]:
    """Build >= 50 fixed topics strictly from training posts (seen creators only)."""
    if train_posts_df["is_unseen_creator"].any():
        raise AssertionError("Unseen creators cannot be used to build fixed topics!")

    texts = (
        train_posts_df.get("title", pd.Series([""] * len(train_posts_df))).fillna("").astype(str)
        + " "
        + train_posts_df.get("tags", pd.Series([""] * len(train_posts_df))).fillna("").astype(str).str.replace("|", " ", regex=False)
    ).str.lower()

    # Extract hashtags first + high-frequency informative 1-2 gram topics
    hashtag_counts: dict[str, int] = {}
    for txt in texts:
        for tag in set(_HASHTAG_RE.findall(txt)):
            hashtag_counts[tag] = hashtag_counts.get(tag, 0) + 1

    vec = CountVectorizer(
        ngram_range=(1, 2),
        min_df=min_doc_freq,
        max_df=0.35,
        stop_words="english",
        token_pattern=r"(?u)\b[a-z][a-z0-9]{2,}\b",
    )
    mat = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()
    counts = np.asarray(mat.sum(axis=0)).ravel()

    ranked_terms = [vocab[i] for i in np.argsort(counts)[::-1]]
    topics: list[str] = []
    seen: set[str] = set()

    for tag, cnt in sorted(hashtag_counts.items(), key=lambda kv: kv[1], reverse=True):
        if cnt >= min_doc_freq and tag not in seen:
            topics.append(tag)
            seen.add(tag)
        if len(topics) >= max(15, n_topics // 3):
            break

    for term in ranked_terms:
        if term not in seen:
            topics.append(term)
            seen.add(term)
        if len(topics) >= n_topics:
            break

    return topics


def tag_posts_with_topics(
    posts_df: pd.DataFrame,
    topics: list[str],
) -> pd.DataFrame:
    """Return exploded DataFrame with columns ['post_id', 'creator_id', 'published_at', 'views', 'topic']."""
    texts = (
        posts_df.get("title", pd.Series([""] * len(posts_df))).fillna("").astype(str)
        + " "
        + posts_df.get("tags", pd.Series([""] * len(posts_df))).fillna("").astype(str).str.replace("|", " ", regex=False)
    ).str.lower()

    # Precompile simple substring/word regex for speed & clarity
    patterns = [(t, re.compile(rf"(?<!\w){re.escape(t)}(?!\w)")) for t in topics]
    rows: list[dict] = []
    for idx, txt in enumerate(texts):
        row = posts_df.iloc[idx]
        matched = [t for t, pat in patterns if pat.search(txt)]
        for t in matched:
            rows.append(
                {
                    "post_id": row["post_id"],
                    "creator_id": str(row["creator_id"]),
                    "published_at": row["published_at"],
                    "views": float(row["views"]),
                    "topic": t,
                }
            )
    return pd.DataFrame(rows)


class TrendScoutForecaster:
    """Global pooled weekly LightGBM regressor predicting forward 4-week growth ratio."""

    FEATURE_NAMES: tuple[str, ...] = (
        "posts_w1",
        "posts_w2",
        "posts_w3",
        "posts_w4",
        "posts_last_4w",
        "posts_prev_4w",
        "trailing_growth_ratio",
        "posts_last_16w_avg_4w",
        "mean_reversion_ratio",
        "unique_creators_last_4w",
        "unique_creators_prev_4w",
        "creator_breadth_growth",
        "median_views_last_4w",
        "views_momentum_ratio",
        "week_of_year",
    )

    def __init__(self, seed: int = 2027) -> None:
        self.seed = seed
        self.model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        )

    @staticmethod
    def build_topic_features_at_date(
        causal_post_topics_df: pd.DataFrame,
        pred_date: datetime,
        eligible_topics: list[str],
    ) -> pd.DataFrame:
        """Compute strictly causal features (< pred_date) for each eligible topic."""
        df = causal_post_topics_df.copy()
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        d_utc = pd.Timestamp(pred_date).tz_convert("UTC") if pd.Timestamp(pred_date).tzinfo else pd.Timestamp(pred_date, tz="UTC")
        df = df[df["published_at"] < d_utc]

        # Pre-slice windows once for speed
        w_slices = [
            df[(df["published_at"] >= d_utc - pd.Timedelta(days=7 * (k + 1))) & (df["published_at"] < d_utc - pd.Timedelta(days=7 * k))]
            for k in range(4)
        ]
        last_4w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=28)) & (df["published_at"] < d_utc)]
        prev_4w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=56)) & (df["published_at"] < d_utc - pd.Timedelta(days=28))]
        last_16w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=112)) & (df["published_at"] < d_utc)]

        w_counts = [s["topic"].value_counts() for s in w_slices]
        c_last_4w = last_4w["topic"].value_counts()
        c_prev_4w = prev_4w["topic"].value_counts()
        c_last_16w = last_16w["topic"].value_counts()

        u_last_4w = last_4w.groupby("topic")["creator_id"].nunique()
        u_prev_4w = prev_4w.groupby("topic")["creator_id"].nunique()
        v_last_4w = last_4w.groupby("topic")["views"].median()
        v_prev_4w = prev_4w.groupby("topic")["views"].median()

        rows: list[dict] = []
        woy = float(d_utc.isocalendar().week)
        for topic in eligible_topics:
            p_w = [int(wc.get(topic, 0)) for wc in w_counts]
            n_last = int(c_last_4w.get(topic, 0))
            n_prev = int(c_prev_4w.get(topic, 0))
            avg_16w = float(c_last_16w.get(topic, 0)) / 4.0

            u_last = int(u_last_4w.get(topic, 0))
            u_prev = int(u_prev_4w.get(topic, 0))
            v_last = float(v_last_4w.get(topic, 0.0))
            v_prev = float(v_prev_4w.get(topic, 0.0))

            rows.append(
                {
                    "topic": topic,
                    "posts_w1": float(p_w[0]),
                    "posts_w2": float(p_w[1]),
                    "posts_w3": float(p_w[2]),
                    "posts_w4": float(p_w[3]),
                    "posts_last_4w": float(n_last),
                    "posts_prev_4w": float(n_prev),
                    "trailing_growth_ratio": (n_last + 5.0) / (n_prev + 5.0),
                    "posts_last_16w_avg_4w": avg_16w,
                    "mean_reversion_ratio": (n_last + 5.0) / (avg_16w + 5.0),
                    "unique_creators_last_4w": float(u_last),
                    "unique_creators_prev_4w": float(u_prev),
                    "creator_breadth_growth": (u_last + 2.0) / (u_prev + 2.0),
                    "median_views_last_4w": float(np.log1p(max(0.0, v_last))),
                    "views_momentum_ratio": float(np.log1p(max(0.0, v_last)) - np.log1p(max(0.0, v_prev))),
                    "week_of_year": woy,
                }
            )
        return pd.DataFrame(rows)

    def fit(
        self,
        train_post_topics_df: pd.DataFrame,
        train_end_date: datetime,
        min_posts_8w: int = 10,
    ) -> int:
        """Train on weekly historical snapshots strictly ending at least 28d before train_end_date."""
        df = train_post_topics_df.copy()
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        end_utc = pd.Timestamp(train_end_date).tz_convert("UTC") if pd.Timestamp(train_end_date).tzinfo else pd.Timestamp(train_end_date, tz="UTC")
        df = df[df["published_at"] < end_utc]
        if df.empty:
            raise ValueError("Empty training post-topics dataframe")

        min_ts = df["published_at"].min() + pd.Timedelta(days=112)
        max_origin = end_utc - pd.Timedelta(days=28)
        origins: list[datetime] = []
        cur = min_ts
        while cur <= max_origin:
            origins.append(cur.to_pydatetime())
            cur += pd.Timedelta(days=7)

        panel_frames: list[pd.DataFrame] = []
        for d in origins:
            d_utc = pd.Timestamp(d).tz_convert("UTC") if pd.Timestamp(d).tzinfo else pd.Timestamp(d, tz="UTC")
            hist_8w = df[(df["published_at"] >= d_utc - pd.Timedelta(days=56)) & (df["published_at"] < d_utc)]
            counts_8w = hist_8w["topic"].value_counts()
            elig = sorted(counts_8w[counts_8w >= min_posts_8w].index.tolist())
            if not elig:
                continue

            feats = self.build_topic_features_at_date(df[df["published_at"] < d_utc], d, elig)
            next_4w = df[(df["published_at"] >= d_utc) & (df["published_at"] < d_utc + pd.Timedelta(days=28))]["topic"].value_counts()
            feats["target_growth"] = [
                (int(next_4w.get(t, 0)) + 5.0) / (n_last + 5.0)
                for t, n_last in zip(feats["topic"], feats["posts_last_4w"])
            ]
            panel_frames.append(feats)

        if not panel_frames:
            raise ValueError("No valid training origins with >= 10 posts in 8w")

        panel = pd.concat(panel_frames, ignore_index=True)
        x = panel[list(self.FEATURE_NAMES)].to_numpy(dtype=float)
        y = np.log(panel["target_growth"].to_numpy(dtype=float))
        self.model.fit(x, y)
        return len(panel)

    def predict_growth_scores(
        self,
        causal_post_topics_df: pd.DataFrame,
        pred_date: datetime,
        eligible_topics: list[str],
    ) -> dict[str, float]:
        """Return predicted forward 4-week growth ratio per eligible topic."""
        feats = self.build_topic_features_at_date(
            causal_post_topics_df, pred_date, eligible_topics
        )
        if feats.empty:
            return {}
        x = feats[list(self.FEATURE_NAMES)].to_numpy(dtype=float)
        pred_growth = np.exp(self.model.predict(x))
        return {
            str(t): float(g) for t, g in zip(feats["topic"], pred_growth)
        }

    def predict_top10(
        self,
        causal_post_topics_df: pd.DataFrame,
        pred_date: datetime,
        eligible_topics: list[str],
    ) -> list[str]:
        """Return top-10 fastest-growing predicted topic names."""
        scores = self.predict_growth_scores(causal_post_topics_df, pred_date, eligible_topics)
        return [t for t, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:10]]
