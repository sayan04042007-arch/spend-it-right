"""Agent 1 (Influencer Intel): Quantile L1/LightGBM + CQR + 28-day delivery model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from spend_it_right.features import NUMERIC_FEATURE_NAMES
from spend_it_right.splits import assert_no_banned_features, eligible_prior_posts_for_metadata


@dataclass
class IntervalPrediction:
    """Point prediction (log & raw) and calibrated 80% interval."""

    log_pred: float
    log_low: float
    log_high: float
    raw_expected: float
    raw_low: float
    raw_high: float


class InfluencerIntelModel:
    """Trains LightGBM Quantile Regressors (0.10, 0.50, 0.90) + text SVD + CQR calibration."""

    def __init__(self, seed: int = 2027, svd_dim: int = 24) -> None:
        self.seed = seed
        self.svd_dim = svd_dim
        self.tfidf = TfidfVectorizer(
            max_features=3_000, ngram_range=(1, 2), min_df=2, stop_words="english"
        )
        self.svd: TruncatedSVD | None = None
        self.text_ridge = Ridge(alpha=5.0)
        self.models: dict[float, lgb.LGBMRegressor] = {}
        self.cqr_margin: float = 0.0
        self.smearing_factor: float = 1.0
        self.feature_cols: list[str] = []

    def _build_design_matrix(
        self, df: pd.DataFrame, fit_text: bool = False
    ) -> np.ndarray:
        assert_no_banned_features(list(NUMERIC_FEATURE_NAMES))
        x_num = df[list(NUMERIC_FEATURE_NAMES)].to_numpy(dtype=float)

        texts = df.get("caption_text", pd.Series([""] * len(df))).fillna("").astype(str)
        if fit_text:
            non_empty = texts[texts.str.len() > 0]
            if len(non_empty) >= 10:
                mat = self.tfidf.fit_transform(texts)
                n_comp = max(2, min(self.svd_dim, mat.shape[1] - 1, mat.shape[0] - 1))
                self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
                x_txt = self.svd.fit_transform(mat)
            else:
                self.svd = None
                x_txt = np.zeros((len(df), 0), dtype=float)
        else:
            if self.svd is not None:
                mat = self.tfidf.transform(texts)
                x_txt = self.svd.transform(mat)
            else:
                x_txt = np.zeros((len(df), 0), dtype=float)

        if fit_text:
            self.feature_cols = list(NUMERIC_FEATURE_NAMES) + [
                f"svd_{i}" for i in range(x_txt.shape[1])
            ]
        return np.hstack([x_num, x_txt]) if x_txt.shape[1] > 0 else x_num

    def fit(self, train_df: pd.DataFrame, tuning_df: pd.DataFrame) -> dict[str, float]:
        """Fit strictly on seen-creator train_df and calibrate CQR & smearing on seen-creator tuning_df."""
        if train_df["is_unseen_creator"].any() or tuning_df["is_unseen_creator"].any():
            raise AssertionError("Unseen creators leaked into training or tuning!")

        x_train = self._build_design_matrix(train_df, fit_text=True)
        y_train = train_df["target_y"].to_numpy(dtype=float)

        # Fit auxiliary Ridge on text+num for subtle linear blending with median GBDT
        self.text_ridge.fit(x_train, y_train)

        for alpha in (0.10, 0.50, 0.90):
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=260,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.seed,
                verbose=-1,
            )
            reg.fit(x_train, y_train)
            self.models[alpha] = reg

        # Conformalized Quantile Regression (CQR) on tuning_df (strictly seen creators)
        x_tune = self._build_design_matrix(tuning_df, fit_text=False)
        y_tune = tuning_df["target_y"].to_numpy(dtype=float)
        q10 = self.models[0.10].predict(x_tune)
        q50 = 0.85 * self.models[0.50].predict(x_tune) + 0.15 * self.text_ridge.predict(x_tune)
        q90 = self.models[0.90].predict(x_tune)

        # Ensure monotonicity before CQR calibration
        low_raw = np.minimum(q10, q50)
        high_raw = np.maximum(q90, q50)

        # Nonconformity scores E_i = max(low_i - y_i, y_i - high_i)
        scores = np.maximum(low_raw - y_tune, y_tune - high_raw)
        n = len(scores)
        # Target exact 80% coverage (finite-sample conformal quantile)
        level = min(0.99, (0.80 * (n + 1)) / max(1, n))
        self.cqr_margin = float(np.quantile(scores, level))

        # Duan smearing factor on tuning residuals for unbiased log -> raw view expectation
        # Clip extreme tails at 99th percentile to prevent single viral outliers blowing up expectations
        resids = y_tune - q50
        raw_smear = float(np.mean(np.exp(np.clip(resids, -4.0, 2.5))))
        self.smearing_factor = float(np.clip(raw_smear, 0.90, 2.25))

        cal_low = low_raw - self.cqr_margin
        cal_high = high_raw + self.cqr_margin
        coverage = float(np.mean((y_tune >= cal_low) & (y_tune <= cal_high)))
        tune_mae = float(np.mean(np.abs(y_tune - q50)))
        return {
            "tuning_mae": tune_mae,
            "cqr_margin": self.cqr_margin,
            "tuning_coverage": coverage,
            "smearing_factor": self.smearing_factor,
        }

    def predict_batch(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (log_med, log_low, log_high) arrays."""
        x = self._build_design_matrix(df, fit_text=False)
        q10 = self.models[0.10].predict(x)
        q50 = 0.85 * self.models[0.50].predict(x) + 0.15 * self.text_ridge.predict(x)
        q90 = self.models[0.90].predict(x)

        low = np.minimum(q10, q50) - self.cqr_margin
        high = np.maximum(q90, q50) + self.cqr_margin
        # Keep point estimate strictly inside [low, high]
        med = np.clip(q50, low, high)
        return med, low, high

    def predict_raw_expectations(
        self, df: pd.DataFrame, usual_results: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert log-ratio predictions into raw view expectations [low, expected, high]."""
        log_med, log_low, log_high = self.predict_batch(df)
        base = usual_results + 1.0
        raw_low = np.maximum(0.0, base * np.exp(log_low) - 1.0)
        raw_med = np.maximum(raw_low, base * np.exp(log_med) * self.smearing_factor - 1.0)
        raw_high = np.maximum(raw_med, base * np.exp(log_high) - 1.0)
        return raw_med, raw_low, raw_high


def estimate_delivery_probabilities(
    creator_posts: pd.DataFrame,
    plan_date: datetime,
) -> tuple[float, float, float]:
    """Causal 28-day cadence model: P(posts >= 1), P(posts >= 2), P(posts >= 3)."""
    prior = eligible_prior_posts_for_metadata(creator_posts, plan_date)
    if len(prior) < 3:
        return (0.50, 0.25, 0.10)

    plan_utc = pd.Timestamp(plan_date).tz_convert("UTC") if pd.Timestamp(plan_date).tzinfo else pd.Timestamp(plan_date, tz="UTC")
    ts = pd.to_datetime(prior["published_at"], utc=True)

    # Empirical counts across rolling historical 28-day blocks ending before plan_utc
    oldest = ts.iloc[0]
    span_days = max(28.0, (plan_utc - oldest).total_seconds() / 86400.0)
    n_blocks = min(12, max(1, int(span_days // 28)))
    counts_28d: list[int] = []
    for b in range(n_blocks):
        win_end = plan_utc - pd.Timedelta(days=28 * b)
        win_start = win_end - pd.Timedelta(days=28)
        c = int(((ts >= win_start) & (ts < win_end)).sum())
        counts_28d.append(c)

    # Weight recent 28d blocks higher while keeping Beta-smoothed empirical frequency
    arr = np.array(counts_28d, dtype=float)
    weights = np.exp(-0.20 * np.arange(len(arr)))
    weights /= weights.sum()

    # Smooth toward recent 28-day activity so bursty/dormant creators don't overpromise
    p1 = float(np.sum(weights * (arr >= 1.0)))
    p2 = float(np.sum(weights * (arr >= 2.0)))
    p3 = float(np.sum(weights * (arr >= 3.0)))

    # Conservative Laplace shrinkage (prior pseudo-count 0.5)
    p1 = float(np.clip(0.90 * p1 + 0.10 * 0.85, 0.10, 0.99))
    p2 = float(np.clip(min(p1, 0.90 * p2 + 0.10 * 0.60), 0.05, p1))
    p3 = float(np.clip(min(p2, 0.90 * p3 + 0.10 * 0.40), 0.02, p2))
    return (p1, p2, p3)
