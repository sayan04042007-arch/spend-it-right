"""Agent 3 (Campaign Auditor): 3-channel anomaly detector + deterministic brief-fit rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class CreatorAuditReport:
    """Trust & anomaly channels for a single creator."""

    creator_id: str
    burst_score: float
    gap_score: float
    drift_score: float
    combined_risk: float
    flags: tuple[str, ...]


class CampaignAuditor:
    """3-channel unsupervised detector for bursts, gap deletions, and topic hijacks."""

    def __init__(
        self,
        w_burst: float = 1.0,
        w_gap: float = 1.0,
        w_drift: float = 1.15,
    ) -> None:
        self.w_burst = w_burst
        self.w_gap = w_gap
        self.w_drift = w_drift

    @staticmethod
    def _burst_channel(g: pd.DataFrame, result_col: str = "views") -> float:
        """Detect 5x multi-post bursts inside any 14-day window."""
        vals = g[result_col].to_numpy(dtype=float)
        ts_sec = pd.to_datetime(g["published_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
        if len(vals) < 6:
            return 0.0

        log_vals = np.log1p(np.maximum(vals, 0.0))
        med = float(np.median(log_vals))
        mad = float(np.median(np.abs(log_vals - med)))

        best_win_z = 0.0
        win_sec = 14 * 86_400
        for i in range(len(ts_sec)):
            end_i = int(np.searchsorted(ts_sec, ts_sec[i] + win_sec, side="left"))
            if end_i - i < 2:
                continue
            in_win = log_vals[i:end_i]
            out_win = np.concatenate([log_vals[:i], log_vals[end_i:]])
            ref_med = float(np.median(out_win)) if len(out_win) >= 5 else med
            ref_mad = float(np.median(np.abs(out_win - ref_med))) if len(out_win) >= 5 else mad
            ref_scale = max(1.4826 * ref_mad, 0.25)
            win_stat = float(np.percentile(in_win, 25))
            z = (win_stat - ref_med) / ref_scale
            if z > best_win_z:
                best_win_z = z

        # Also evaluate consecutive-pair ratio vs local prior median
        best_pair = 0.0
        for i in range(11, len(vals)):
            usual = max(1.0, float(np.median(vals[max(0, i - 11) : i - 1])))
            pair_min = min(vals[i - 1] / usual, vals[i] / usual)
            if pair_min > best_pair:
                best_pair = pair_min

        return float(0.65 * best_win_z + 0.35 * np.log1p(max(0.0, best_pair - 1.0)))

    @staticmethod
    def _gap_channel(g: pd.DataFrame) -> float:
        """Detect deleted continuous stretches via extreme inter-post gap tail vs own cadence."""
        ts = pd.to_datetime(g["published_at"], utc=True).sort_values()
        if len(ts) < 6:
            return 0.0
        gaps_days = np.diff(ts.to_numpy(dtype="datetime64[s]").astype("int64")) / 86400.0
        if len(gaps_days) < 4:
            return 0.0
        max_gap = float(np.max(gaps_days))
        sorted_gaps = np.sort(gaps_days)
        # Compare max gap against typical cadence excluding the max gap itself
        bulk_gaps = sorted_gaps[:-1]
        typical = max(0.5, float(np.percentile(bulk_gaps, 75)))
        total_span = max(1.0, float(np.sum(gaps_days)))

        gap_ratio = max_gap / typical
        span_share = max_gap / total_span
        # Significant stretch deletion leaves a large gap multiple AND large fraction of history empty
        return float(np.log1p(max(0.0, gap_ratio - 2.0)) * (1.0 + 3.0 * span_share))

    @staticmethod
    def _drift_channel(g: pd.DataFrame) -> float:
        """Detect semantic/topic hijack in the last 5 posts vs earlier creator centroid."""
        if len(g) < 12:
            return 0.0
        titles = (
            g.get("title", pd.Series([""] * len(g))).fillna("").astype(str)
            + " "
            + g.get("tags", pd.Series([""] * len(g))).fillna("").astype(str).str.replace("|", " ", regex=False)
        ).tolist()
        hist_texts = titles[:-5]
        recent_texts = titles[-5:]

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=2_000,
            stop_words="english",
        )
        try:
            mat = vec.fit_transform(titles).toarray()
        except ValueError:
            return 0.0

        # L2-normalize rows safely
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = mat / norms

        hist_vecs = normed[:-5]
        recent_vecs = normed[-5:]
        centroid = hist_vecs.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm < 1e-8:
            return 0.0
        centroid /= c_norm

        hist_sims = hist_vecs @ centroid
        recent_sims = recent_vecs @ centroid

        hist_med = float(np.median(hist_sims))
        hist_iqr = max(0.05, float(np.percentile(hist_sims, 75) - np.percentile(hist_sims, 25)))
        recent_med = float(np.median(recent_sims))
        # Positive score when recent 5 posts are unusually far from historical centroid
        drop_z = max(0.0, (hist_med - recent_med) / hist_iqr)

        # Also check whether the 5 recent posts cohere with *each other* while diverging from history
        recent_cent = recent_vecs.mean(axis=0)
        rc_norm = float(np.linalg.norm(recent_cent))
        cohesion = float(np.mean(recent_vecs @ (recent_cent / max(rc_norm, 1e-8)))) if rc_norm > 1e-8 else 0.0
        return float(drop_z * (0.7 + 0.6 * cohesion))

    def score_creators(
        self,
        posts_df: pd.DataFrame,
        result_col: str = "views",
    ) -> dict[str, CreatorAuditReport]:
        """Score every creator using robust cross-creator z-normalization per channel."""
        raw_rows: list[tuple[str, float, float, float]] = []
        for cid, grp in posts_df.groupby("creator_id"):
            g = grp.sort_values("published_at")
            b = self._burst_channel(g, result_col=result_col)
            gp = self._gap_channel(g)
            dr = self._drift_channel(g)
            raw_rows.append((str(cid), b, gp, dr))

        if not raw_rows:
            return {}

        cids = [r[0] for r in raw_rows]
        b_arr = np.array([r[1] for r in raw_rows], dtype=float)
        g_arr = np.array([r[2] for r in raw_rows], dtype=float)
        d_arr = np.array([r[3] for r in raw_rows], dtype=float)

        def _robust_z(arr: np.ndarray) -> np.ndarray:
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            std = float(np.std(arr))
            scale = max(1.4826 * mad, 0.5 * std, 1e-4)
            return np.maximum(0.0, (arr - med) / scale)

        bz = _robust_z(b_arr)
        gz = _robust_z(g_arr)
        dz = _robust_z(d_arr)

        # Max-dominant + weighted sum catches single-mode tampering cleanly
        reports: dict[str, CreatorAuditReport] = {}
        for i, cid in enumerate(cids):
            weighted_channels = (
                self.w_burst * bz[i],
                self.w_gap * gz[i],
                self.w_drift * dz[i],
            )
            combined = float(max(weighted_channels) + 0.20 * sum(weighted_channels))
            flags: list[str] = []
            if bz[i] >= 2.0:
                flags.append(f"Suspicious multi-post result spike (z={bz[i]:.1f})")
            if gz[i] >= 2.0:
                flags.append(f"Large unexplained posting history gap (z={gz[i]:.1f})")
            if dz[i] >= 2.0:
                flags.append(f"Recent 5 posts diverge sharply from historical topics (z={dz[i]:.1f})")
            reports[cid] = CreatorAuditReport(
                creator_id=cid,
                burst_score=float(bz[i]),
                gap_score=float(gz[i]),
                drift_score=float(dz[i]),
                combined_risk=combined,
                flags=tuple(flags),
            )
        return reports

    def rank_least_trusted(
        self,
        posts_df: pd.DataFrame,
        top_k: int = 10,
        result_col: str = "views",
    ) -> list[CreatorAuditReport]:
        """Return the top_k least-trusted creators sorted highest-risk first."""
        reports = self.score_creators(posts_df, result_col=result_col)
        return sorted(reports.values(), key=lambda r: r.combined_risk, reverse=True)[:top_k]


def evaluate_fixed_brief_fit(
    creator_prior_posts: pd.DataFrame,
    brief_topics: list[str],
    avoid_terms: list[str],
    min_topic_hits: int = 2,
) -> tuple[bool, str, list[str]]:
    """Deterministic frozen brief-fit & avoid-list classifier (Page 15)."""
    if creator_prior_posts.empty:
        return False, "No prior posts available", []

    texts = (
        creator_prior_posts.get("title", pd.Series([""] * len(creator_prior_posts))).fillna("").astype(str)
        + " "
        + creator_prior_posts.get("tags", pd.Series([""] * len(creator_prior_posts))).fillna("").astype(str)
    ).str.lower()
    joined = " ".join(texts.tolist())

    # Check avoid terms first across recent 15 posts
    recent_joined = " ".join(texts.tail(15).tolist())
    for term in avoid_terms:
        clean_term = term.strip().lower()
        if not clean_term:
            continue
        # Match individual core avoid keywords (>= 4 chars) if phrased like "violent or adult content"
        subwords = [w for w in clean_term.replace("or", " ").split() if len(w) >= 4 and w not in {"content", "claims"}]
        for sw in subwords:
            if sw in recent_joined:
                return False, f"Triggered avoid keyword '{sw}' in recent posts", []

    matched_topics: list[str] = []
    total_hits = 0
    for topic in brief_topics:
        clean_t = topic.strip().lower()
        if not clean_t:
            continue
        subwords = [w for w in clean_t.replace(";", " ").split() if len(w) >= 3]
        hits = sum(joined.count(sw) for sw in subwords)
        if hits > 0:
            matched_topics.append(topic)
            total_hits += hits

    if total_hits < min_topic_hits:
        return False, f"Insufficient brief-topic alignment ({total_hits} keyword hits < {min_topic_hits})", []

    return True, f"Matched brief topics: {', '.join(matched_topics[:4])}", matched_topics
