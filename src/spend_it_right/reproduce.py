"""One-command reproducible evaluation & artifact builder (Pages 8, 10, 12-16)."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from spend_it_right.agents.campaign_auditor import CampaignAuditor, evaluate_fixed_brief_fit
from spend_it_right.agents.influencer_intel import (
    InfluencerIntelModel,
    estimate_delivery_probabilities,
)
from spend_it_right.agents.trend_scout import (
    TrendScoutForecaster,
    build_fixed_topics_from_train,
    tag_posts_with_topics,
)
from spend_it_right.config import ARTIFACTS_DIR, PROJECT_ROOT, RAW_DATA_DIR, SplitConfig, get_rate_card_band
from spend_it_right.disagreement import detect_agent_conflicts, resolve_conflicts_deterministic
from spend_it_right.evaluation import (
    bootstrap_creator_mae_comparison,
    evaluate_prediction_ranges,
    evaluate_trend_scout,
    generate_corrupted_auditor_draw,
    largest_jump_baseline_scores,
)
from spend_it_right.features import build_supervised_dataset, extract_creator_post_features
from spend_it_right.planner import most_followed_baseline_plan, solve_spending_plan
from spend_it_right.schemas import CampaignBrief, CreatorCandidate
from spend_it_right.splits import (
    assign_post_splits,
    build_split_boundaries,
    compute_log_target,
    compute_usual_result,
    eligible_prior_posts_for_metadata,
    eligible_prior_posts_for_results,
)


def _compute_topic_momentum_column(
    tagged_df: pd.DataFrame,
    topics: list[str],
    eval_ts_list: list[datetime] | None = None,
) -> pd.DataFrame:
    """Attach strictly causal trailing topic momentum to posts (no future leakage)."""
    pt = tag_posts_with_topics(tagged_df, topics)
    if pt.empty:
        out = tagged_df.copy()
        out["trend_topic_momentum"] = 0.0
        return out

    pt["published_at"] = pd.to_datetime(pt["published_at"], utc=True)
    # Daily cumulative topic counts for fast causal trailing 28d vs prev 28d lookup
    pt["pub_day"] = pt["published_at"].dt.floor("D")
    daily = pt.groupby(["topic", "pub_day"]).size().unstack(fill_value=0).sort_index(axis=1)
    all_days = pd.date_range(daily.columns.min(), daily.columns.max() + pd.Timedelta(days=1), freq="D", tz="UTC")
    daily = daily.reindex(columns=all_days, fill_value=0)
    roll_28 = daily.T.rolling(window=28, min_periods=1).sum().T.shift(1, axis=1).fillna(0.0)
    prev_28 = roll_28.shift(28, axis=1).fillna(0.0)
    momentum_mat = np.log((roll_28 + 5.0) / (prev_28 + 5.0))

    # Map each post to max causal momentum of its matched topics on pub_day
    post_topics_map: dict[Any, list[str]] = {}
    for row in pt.itertuples(index=False):
        post_topics_map.setdefault(row.post_id, []).append(row.topic)

    mom_scores = []
    days_index = {d: i for i, d in enumerate(momentum_mat.columns)}
    topic_index = {t: i for i, t in enumerate(momentum_mat.index)}
    m_vals = momentum_mat.to_numpy(dtype=float)

    pub_days = pd.to_datetime(tagged_df["published_at"], utc=True).dt.floor("D")
    for pid, day in zip(tagged_df["post_id"], pub_days):
        ts = post_topics_map.get(pid)
        d_i = days_index.get(day)
        if not ts or d_i is None:
            mom_scores.append(0.0)
            continue
        vals = [m_vals[topic_index[t], d_i] for t in ts if t in topic_index]
        mom_scores.append(float(max(vals)) if vals else 0.0)

    out = tagged_df.copy()
    out["trend_topic_momentum"] = mom_scores
    return out


def _evaluate_3_post_unseen(
    tagged_df: pd.DataFrame,
    model: InfluencerIntelModel,
    single_snapshot: bool = True,
    lag_days: int = 7,
) -> dict[str, float]:
    """Page 13: repeat unseen-creator test showing the model ONLY their latest 3 earlier posts."""
    unseen_test = tagged_df[(tagged_df["is_unseen_creator"]) & (tagged_df["time_split"] == "final_test")]
    rows = []
    actual_targets = []
    for cid, grp in tagged_df[tagged_df["is_unseen_creator"]].groupby("creator_id"):
        g = grp.sort_values("published_at")
        for row in g[g["time_split"] == "final_test"].itertuples(index=False):
            full_prior = eligible_prior_posts_for_results(g, row.published_at, single_snapshot=single_snapshot, lag_days=lag_days)
            true_usual = compute_usual_result(full_prior)
            if true_usual is None:
                continue
            feats_3 = extract_creator_post_features(
                creator_posts=g,
                pred_ts=row.published_at,
                caption_title=getattr(row, "title", ""),
                duration_sec=float(getattr(row, "duration_sec", 0.0) or 0.0),
                trend_topic_momentum=float(getattr(row, "trend_topic_momentum", 0.0) or 0.0),
                single_snapshot=single_snapshot,
                lag_days=lag_days,
                max_history_posts=3,
            )
            if feats_3 is None:
                continue
            # Adjust target offset so model prediction relative to 3-post median aligns cleanly
            rows.append(feats_3)
            actual_targets.append(compute_log_target(float(row.views), true_usual))

    if not rows:
        return {"mae_3post": float("nan"), "usual_baseline_mae": float("nan"), "n_posts": 0}
    df3 = pd.DataFrame(rows)
    y_true = np.array(actual_targets, dtype=float)
    y_pred, _, _ = model.predict_batch(df3)
    return {
        "mae_3post": float(np.mean(np.abs(y_true - y_pred))),
        "usual_baseline_mae": float(np.mean(np.abs(y_true))),
        "n_posts": len(y_true),
    }


def _run_200_post_llm_baseline(
    tagged_df: pd.DataFrame,
    sup_df: pd.DataFrame,
    model_preds_series: pd.Series,
    seed: int,
    out_path: Path,
) -> dict[str, Any]:
    """Page 13: 200 random final-test posts (100 seen + 100 unseen), caption + date + 10 prior results, NO creator name."""
    final_df = sup_df[sup_df["time_split"] == "final_test"].copy()
    final_df["model_pred_log"] = model_preds_series.reindex(final_df.index)

    seen_pool = final_df[~final_df["is_unseen_creator"]]
    unseen_pool = final_df[final_df["is_unseen_creator"]]
    rng = np.random.default_rng(seed)

    n_seen = min(100, len(seen_pool))
    n_unseen = min(100, len(unseen_pool))
    s_idx = rng.choice(seen_pool.index.to_numpy(), size=n_seen, replace=False) if n_seen else np.array([], dtype=int)
    u_idx = rng.choice(unseen_pool.index.to_numpy(), size=n_unseen, replace=False) if n_unseen else np.array([], dtype=int)
    sample_df = pd.concat([final_df.loc[s_idx], final_df.loc[u_idx]], ignore_index=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    if not api_key:
        return {
            "status": "skipped_no_gemini_key",
            "n_sampled": len(sample_df),
            "note": "Set GEMINI_API_KEY in .env to run and save the exact 200-post LLM baseline.",
        }

    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    client = genai.Client(api_key=api_key)
    grouped_posts = {str(cid): grp.sort_values("published_at") for cid, grp in tagged_df.groupby("creator_id")}

    records: list[dict] = []
    for row in sample_df.itertuples():
        g = grouped_posts[str(row.creator_id)]
        res_prior = eligible_prior_posts_for_results(g, row.published_at, single_snapshot=True, lag_days=7).tail(10)
        prior_list = [int(v) for v in res_prior["views"].tolist()]
        prompt = (
            "Predict the view count (single integer) for this upcoming social post.\n"
            "You are given ONLY the post date, caption/title, and the creator's 10 prior post view counts "
            "(oldest to newest). Do not ask for the creator's name. Reply with ONLY an integer.\n"
            f"Date: {row.published_at.strftime('%Y-%m-%d')}\n"
            f"Caption: {row.caption_text}\n"
            f"10 prior views: {prior_list}\n"
        )
        pred_views = float(row.usual_result)
        raw_reply = ""
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=24),
            )
            raw_reply = (resp.text or "").strip()
            digits = "".join(ch for ch in raw_reply.replace(",", "") if ch.isdigit())
            if digits:
                pred_views = float(digits)
        except Exception as exc:
            raw_reply = f"ERROR: {exc}"

        llm_log_pred = compute_log_target(pred_views, float(row.usual_result))
        records.append(
            {
                "post_id": row.post_id,
                "creator_id": str(row.creator_id),
                "is_unseen_creator": bool(row.is_unseen_creator),
                "model_name": model_name,
                "prompt": prompt,
                "raw_answer": raw_reply,
                "llm_pred_views": pred_views,
                "llm_pred_log": llm_log_pred,
                "model_pred_log": float(row.model_pred_log),
                "actual_target_log": float(row.target_y),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    rec_df = pd.DataFrame(records)
    seen_rec = rec_df[~rec_df["is_unseen_creator"]]
    unseen_rec = rec_df[rec_df["is_unseen_creator"]]

    def _boot(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n_posts": 0}
        comp = bootstrap_creator_mae_comparison(
            sub["creator_id"],
            sub["actual_target_log"].to_numpy(),
            sub["model_pred_log"].to_numpy(),
            sub["llm_pred_log"].to_numpy(),
            n_boot=1_000,
            seed=seed,
        )
        return comp.__dict__

    return {
        "status": "completed",
        "model_name": model_name,
        "artifact_path": str(out_path),
        "seen_vs_llm": _boot(seen_rec),
        "unseen_vs_llm": _boot(unseen_rec),
    }


def _build_candidates_at_plan_date(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
    plan_date: datetime,
    brief: CampaignBrief,
    ii_model: InfluencerIntelModel,
    ts_model: TrendScoutForecaster,
    fixed_topics: list[str],
    auditor: CampaignAuditor,
    use_trend_scout: bool = True,
    use_auditor: bool = True,
    use_usual_only: bool = False,
    baseline_log_band: tuple[float, float] = (-1.0, 1.0),
    pre_tagged_pt: pd.DataFrame | None = None,
    precomputed_audit: dict | None = None,
) -> tuple[list[CreatorCandidate], dict[str, pd.DataFrame]]:
    """Build strictly causal CreatorCandidate objects as of plan_date (zero future captions!)."""
    df = posts_df.copy()
    df["creator_id"] = df["creator_id"].astype(str)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    d_utc = pd.Timestamp(plan_date).tz_convert("UTC") if pd.Timestamp(plan_date).tzinfo else pd.Timestamp(plan_date, tz="UTC")
    causal_posts = df[df["published_at"] < d_utc]

    # Causal Trend Scout topic scores at plan_date
    topic_scores: dict[str, float] = {}
    if use_trend_scout and fixed_topics:
        if pre_tagged_pt is not None:
            pt = pre_tagged_pt[pre_tagged_pt["published_at"] < d_utc]
        else:
            pt = tag_posts_with_topics(causal_posts, fixed_topics)
        if not pt.empty:
            counts_8w = pt[pt["published_at"] >= d_utc - pd.Timedelta(days=56)]["topic"].value_counts()
            elig_topics = sorted(counts_8w[counts_8w >= 10].index.tolist())
            if elig_topics:
                topic_scores = ts_model.predict_growth_scores(pt, plan_date, elig_topics)

    # Causal Campaign Auditor scores up to plan_date
    if not use_auditor:
        audit_reports = {}
    elif precomputed_audit is not None:
        audit_reports = precomputed_audit
    else:
        audit_reports = auditor.score_creators(causal_posts)
    risk_vals = [r.combined_risk for r in audit_reports.values()]
    flag_cutoff = float(np.percentile(risk_vals, 85)) if risk_vals else 2.5

    creators_map = {str(r["creator_id"]): r for _, r in creators_df.iterrows()}
    future_by_creator: dict[str, pd.DataFrame] = {}

    # Slice future 28-day posts ONLY for evaluator accounting (never passed to model!)
    future_28d = df[(df["published_at"] >= d_utc) & (df["published_at"] < d_utc + pd.Timedelta(days=28))]
    for cid, fgrp in future_28d.groupby("creator_id"):
        future_by_creator[str(cid)] = fgrp.sort_values("published_at")

    pending_meta: list[dict[str, Any]] = []
    pending_feats: list[dict[str, Any]] = []

    for cid, grp in causal_posts.groupby("creator_id"):
        cid_str = str(cid)
        c_meta = creators_map.get(cid_str)
        if c_meta is None:
            continue
        g = grp.sort_values("published_at")
        meta_prior = eligible_prior_posts_for_metadata(g, plan_date)
        posts_28d = int((pd.to_datetime(meta_prior["published_at"], utc=True) >= d_utc - pd.Timedelta(days=28)).sum())
        if posts_28d < 3:
            continue  # Page 15 eligibility: at least 3 posts in previous 28 days

        res_prior = eligible_prior_posts_for_results(g, plan_date, single_snapshot=True, lag_days=7)
        usual = compute_usual_result(res_prior)
        if usual is None:
            continue

        fits_brief, fit_reason, matched = evaluate_fixed_brief_fit(
            meta_prior, brief.audience_and_topics, brief.avoid
        )
        t_momentum = float(
            max([np.log(topic_scores.get(t, 1.0)) for t in matched], default=0.0)
        )

        feats = extract_creator_post_features(
            creator_posts=g,
            pred_ts=plan_date,
            caption_title="",  # Page 12 Rule 5: future captions unknown on plan date
            duration_sec=float(meta_prior.get("duration_sec", pd.Series([0.0])).median() or 0.0),
            trend_topic_momentum=t_momentum if use_trend_scout else 0.0,
            single_snapshot=True,
            lag_days=7,
        )
        if feats is None:
            continue

        pending_feats.append(feats)
        pending_meta.append(
            {
                "cid_str": cid_str,
                "c_meta": c_meta,
                "usual": usual,
                "fits_brief": fits_brief,
                "fit_reason": fit_reason,
                "matched": matched,
                "t_momentum": t_momentum if use_trend_scout else 0.0,
                "deliv": estimate_delivery_probabilities(g, plan_date),
            }
        )

    if not pending_feats:
        return [], future_by_creator

    usual_arr = np.array([m["usual"] for m in pending_meta], dtype=float)
    if not use_usual_only:
        raw_m_arr, raw_l_arr, raw_h_arr = ii_model.predict_raw_expectations(
            pd.DataFrame(pending_feats), usual_arr
        )
    else:
        raw_m_arr = usual_arr.copy()
        raw_l_arr = np.maximum(0.0, (usual_arr + 1.0) * np.exp(baseline_log_band[0]) - 1.0)
        raw_h_arr = np.maximum(raw_m_arr, (usual_arr + 1.0) * np.exp(baseline_log_band[1]) - 1.0)

    candidates: list[CreatorCandidate] = []
    for i, m in enumerate(pending_meta):
        cid_str = m["cid_str"]
        c_meta = m["c_meta"]
        exp_v = float(raw_m_arr[i])
        low_v = float(raw_l_arr[i])
        high_v = float(raw_h_arr[i])
        t_momentum = float(m["t_momentum"])
        if not use_usual_only and use_trend_scout and t_momentum > 0:
            uplift = float(np.clip(1.0 + 0.12 * t_momentum, 0.90, 1.25))
            exp_v *= uplift
            low_v *= uplift
            high_v *= uplift

        rep = audit_reports.get(cid_str)
        risk_score = rep.combined_risk if rep else 0.0
        flagged = bool(rep and (len(rep.flags) > 0 or rep.combined_risk >= flag_cutoff))
        f_count = int(c_meta["follower_count"])
        band_name, price = get_rate_card_band(f_count)

        candidates.append(
            CreatorCandidate(
                creator_id=cid_str,
                creator_name=str(c_meta["creator_name"]),
                follower_count=f_count,
                price_per_post_inr=price,
                band_name=band_name,
                is_mega=f_count >= 1_000_000,
                usual_result=float(m["usual"]),
                fits_brief=bool(m["fits_brief"]),
                brief_fit_reason=str(m["fit_reason"]),
                expected_views_per_post=exp_v,
                low_views_per_post=min(low_v, exp_v),
                high_views_per_post=max(high_v, exp_v),
                delivery_probs=m["deliv"],
                trend_score=t_momentum,
                matched_topics=m["matched"],
                auditor_risk_score=risk_score,
                auditor_flagged=flagged,
                auditor_flags=list(rep.flags) if rep else [],
            )
        )
    return candidates, future_by_creator


def _score_plan_realized_views(
    alloc_pairs: list[tuple[str, int]],
    future_by_creator: dict[str, pd.DataFrame],
    corrupted_cids: set[str] | None = None,
) -> float:
    """Page 15: sum results of bought posts published in next 28d; missing/altered = 0."""
    corrupted = corrupted_cids or set()
    total = 0.0
    for cid, k_posts in alloc_pairs:
        if cid in corrupted:
            continue
        fgrp = future_by_creator.get(cid)
        if fgrp is None or fgrp.empty:
            continue
        total += float(fgrp.head(k_posts)["views"].sum())
    return total


def run_reproduce(
    raw_dir: Path = RAW_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    seed: int = 2027,
) -> dict[str, Any]:
    """Execute the entire frozen pipeline from raw data to rubric outputs."""
    load_dotenv(PROJECT_ROOT / ".env")
    creators_path = raw_dir / "creators.parquet"
    posts_path = raw_dir / "posts.parquet"
    manifest_path = raw_dir / "collection_manifest.json"
    if not (creators_path.exists() and posts_path.exists() and manifest_path.exists()):
        raise FileNotFoundError(
            f"Missing raw data files in {raw_dir}. Run scripts/fetch_youtube.py first."
        )

    creators_df = pd.read_parquet(creators_path)
    posts_df = pd.read_parquet(posts_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    collection_date = datetime.fromisoformat(manifest["collection_date_utc"])

    cfg = SplitConfig(seed=seed, single_snapshot=bool(manifest.get("single_snapshot", True)))
    bounds = build_split_boundaries(posts_df, collection_date, cfg)
    tagged = assign_post_splits(posts_df, bounds)

    # 1. Trend Scout (fit strictly on seen creators < final_test_start)
    seen_tagged = tagged[~tagged["is_unseen_creator"]]
    train_posts = seen_tagged[seen_tagged["time_split"] == "train"]
    fixed_topics = build_fixed_topics_from_train(train_posts, n_topics=100, min_doc_freq=15)
    pt_seen = tag_posts_with_topics(seen_tagged, fixed_topics)
    ts_model = TrendScoutForecaster(seed=seed)
    ts_model.fit(
        pt_seen[pd.to_datetime(pt_seen["published_at"], utc=True) < bounds.final_test_start],
        bounds.final_test_start,
        min_posts_8w=10,
    )
    pt_all = tag_posts_with_topics(tagged, fixed_topics)
    trend_results = evaluate_trend_scout(pt_all, bounds.eval_dates, ts_model.predict_top10, min_posts_8w=10)

    # 2. Influencer Intel (with strictly causal topic momentum column & train-only mode aug)
    tagged_with_mom = _compute_topic_momentum_column(tagged, fixed_topics)
    sup_df = build_supervised_dataset(
        tagged_with_mom,
        single_snapshot=cfg.single_snapshot,
        lag_days=cfg.prior_result_lag_days,
        augment_train_modes=True,
        seed=seed,
    )
    train_df = sup_df[(sup_df["time_split"] == "train") & (~sup_df["is_unseen_creator"])]
    tuning_df = sup_df[(sup_df["time_split"] == "tuning") & (~sup_df["is_unseen_creator"])]
    final_seen = sup_df[(sup_df["time_split"] == "final_test") & (~sup_df["is_unseen_creator"])]
    final_unseen = sup_df[(sup_df["time_split"] == "final_test") & (sup_df["is_unseen_creator"])]

    ii_model = InfluencerIntelModel(seed=seed)
    cal_stats = ii_model.fit(train_df, tuning_df)

    seen_med, seen_low, seen_high = ii_model.predict_batch(final_seen)
    unseen_med, unseen_low, unseen_high = ii_model.predict_batch(final_unseen)
    train_y = train_df["target_y"].to_numpy(dtype=float)

    seen_vs_usual = bootstrap_creator_mae_comparison(
        final_seen["creator_id"],
        final_seen["target_y"].to_numpy(dtype=float),
        seen_med,
        np.zeros(len(final_seen)),
        n_boot=1_000,
        seed=seed,
    )
    unseen_vs_usual = bootstrap_creator_mae_comparison(
        final_unseen["creator_id"],
        final_unseen["target_y"].to_numpy(dtype=float),
        unseen_med,
        np.zeros(len(final_unseen)),
        n_boot=1_000,
        seed=seed,
    )
    all_final_mask = sup_df["time_split"] == "final_test"
    all_med = np.concatenate([seen_med, unseen_med]) if len(final_seen) else unseen_med
    # Align predictions back by index for the 200-post LLM baseline
    final_pred_series = pd.Series(index=sup_df.index[all_final_mask], dtype=float)
    final_pred_series.loc[final_seen.index] = seen_med
    final_pred_series.loc[final_unseen.index] = unseen_med

    range_stats = evaluate_prediction_ranges(
        np.concatenate([final_seen["target_y"].to_numpy(), final_unseen["target_y"].to_numpy()]),
        np.concatenate([seen_low, unseen_low]),
        np.concatenate([seen_high, unseen_high]),
        train_y,
    )
    unseen_3post = _evaluate_3_post_unseen(
        tagged_with_mom, ii_model, single_snapshot=cfg.single_snapshot, lag_days=cfg.prior_result_lag_days
    )
    llm_200 = _run_200_post_llm_baseline(
        tagged_with_mom,
        sup_df,
        final_pred_series,
        seed=seed,
        out_path=artifacts_dir / "llm_baseline_200.jsonl",
    )

    # 3. Campaign Auditor: 20 untouched draws (seeds 5000..5019)
    auditor = CampaignAuditor()
    auditor_totals: list[int] = []
    jump_totals: list[int] = []
    by_type_sums = {"5x_burst": 0, "gap_deletion": 0, "topic_hijack": 0}
    for draw_i in range(20):
        altered_df, labels = generate_corrupted_auditor_draw(posts_df, seed=5_000 + draw_i, n_creators=50)
        flagged = {r.creator_id for r in auditor.rank_least_trusted(altered_df, top_k=10)}
        caught = flagged & set(labels.keys())
        auditor_totals.append(len(caught))
        for cid in caught:
            by_type_sums[labels[cid]] += 1
        j_scores = largest_jump_baseline_scores(altered_df)
        j_top10 = {cid for cid, _ in sorted(j_scores.items(), key=lambda kv: kv[1], reverse=True)[:10]}
        jump_totals.append(len(j_top10 & set(labels.keys())))

    # 4. Spending Plan across 5 test dates + baselines + leave-one-agent-out ablations
    brief = CampaignBrief(
        brand="Budget gaming headset",
        goal="Launch awareness",
        audience_and_topics=["gaming", "technology reviews", "headset", "pc"],
        avoid=["violent", "adult"],
        budget_inr=1_000_000,
    )
    base_p10, base_p90 = np.percentile(train_y, [10.0, 90.0])

    plan_dates_report: list[dict] = []
    totals = {
        "full_system": 0.0,
        "most_followed_baseline": 0.0,
        "planner_baseline": 0.0,
        "no_influencer_intel": 0.0,
        "no_trend_scout": 0.0,
        "no_campaign_auditor": 0.0,
    }
    latest_candidates: list[CreatorCandidate] = []
    latest_plan = None

    pt_all["published_at"] = pd.to_datetime(pt_all["published_at"], utc=True)

    for eval_d in bounds.eval_dates:
        d_utc = pd.Timestamp(eval_d).tz_convert("UTC") if pd.Timestamp(eval_d).tzinfo else pd.Timestamp(eval_d, tz="UTC")
        causal_slice = posts_df[pd.to_datetime(posts_df["published_at"], utc=True) < d_utc]
        audit_at_date = auditor.score_creators(causal_slice)

        cands_full, fut_map = _build_candidates_at_plan_date(
            posts_df, creators_df, eval_d, brief, ii_model, ts_model, fixed_topics, auditor,
            use_trend_scout=True, use_auditor=True, use_usual_only=False,
            pre_tagged_pt=pt_all, precomputed_audit=audit_at_date,
        )
        conflicts = detect_agent_conflicts(cands_full)
        resolved = resolve_conflicts_deterministic(conflicts)
        plan_full = solve_spending_plan(cands_full, brief, plan_date=eval_d, disagreements=resolved)
        latest_candidates = cands_full
        latest_plan = plan_full

        mf_pairs = most_followed_baseline_plan(cands_full, brief)

        # Derive usual-only candidates directly without recomputing features/topics/audits
        cands_pb = [
            c.model_copy(
                update={
                    "expected_views_per_post": c.usual_result,
                    "low_views_per_post": min(c.usual_result, max(0.0, (c.usual_result + 1.0) * float(np.exp(base_p10)) - 1.0)),
                    "high_views_per_post": max(c.usual_result, (c.usual_result + 1.0) * float(np.exp(base_p90)) - 1.0),
                    "trend_score": 0.0,
                    "auditor_risk_score": 0.0,
                    "auditor_flagged": False,
                    "auditor_flags": [],
                }
            )
            for c in cands_full
        ]
        plan_pb = solve_spending_plan(cands_pb, brief, plan_date=eval_d, use_auditor=False, use_trend_scout=False)

        cands_no_ii = [
            c.model_copy(
                update={
                    "expected_views_per_post": c.usual_result,
                    "low_views_per_post": min(c.usual_result, max(0.0, (c.usual_result + 1.0) * float(np.exp(base_p10)) - 1.0)),
                    "high_views_per_post": max(c.usual_result, (c.usual_result + 1.0) * float(np.exp(base_p90)) - 1.0),
                }
            )
            for c in cands_full
        ]
        plan_no_ii = solve_spending_plan(cands_no_ii, brief, plan_date=eval_d, disagreements=resolve_conflicts_deterministic(detect_agent_conflicts(cands_no_ii)))

        cands_no_ts, _ = _build_candidates_at_plan_date(
            posts_df, creators_df, eval_d, brief, ii_model, ts_model, fixed_topics, auditor,
            use_trend_scout=False, use_auditor=True, use_usual_only=False,
            pre_tagged_pt=pt_all, precomputed_audit=audit_at_date,
        )
        plan_no_ts = solve_spending_plan(cands_no_ts, brief, plan_date=eval_d, disagreements=resolve_conflicts_deterministic(detect_agent_conflicts(cands_no_ts)), use_trend_scout=False)

        plan_no_ca = solve_spending_plan(cands_full, brief, plan_date=eval_d, disagreements=[], use_auditor=False)

        row_scores = {
            "date": eval_d.isoformat(),
            "full_system": _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_full.allocations], fut_map),
            "most_followed_baseline": _score_plan_realized_views([(c.creator_id, k) for c, k in mf_pairs], fut_map),
            "planner_baseline": _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_pb.allocations], fut_map),
            "no_influencer_intel": _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_no_ii.allocations], fut_map),
            "no_trend_scout": _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_no_ts.allocations], fut_map),
            "no_campaign_auditor": _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_no_ca.allocations], fut_map),
        }
        for k in totals:
            totals[k] += row_scores[k]
        plan_dates_report.append(row_scores)

    # 5. Page 15 Campaign Auditor robustness test: alter 20% of eligible creators pre-plan-date
    corrupted_totals = {"with_auditor": 0.0, "without_auditor": 0.0}
    corrupted_per_date: list[dict] = []
    rng_corr = np.random.default_rng(seed + 99)
    for eval_d in bounds.eval_dates:
        d_utc = pd.Timestamp(eval_d).tz_convert("UTC") if pd.Timestamp(eval_d).tzinfo else pd.Timestamp(eval_d, tz="UTC")
        base_cands, fut_map = _build_candidates_at_plan_date(
            posts_df, creators_df, eval_d, brief, ii_model, ts_model, fixed_topics, auditor,
            use_trend_scout=True, use_auditor=False, use_usual_only=False,
        )
        elig_cids = sorted({c.creator_id for c in base_cands if c.fits_brief})
        n_alter = max(1, int(round(0.20 * len(elig_cids)))) if elig_cids else 0
        altered_set = set(rng_corr.choice(elig_cids, size=n_alter, replace=False).tolist()) if n_alter else set()

        # Alter ONLY posts published strictly before eval_d in the three Page 14 ways
        posts_mod = posts_df.copy()
        posts_mod["creator_id"] = posts_mod["creator_id"].astype(str)
        posts_mod["published_at"] = pd.to_datetime(posts_mod["published_at"], utc=True)
        pre_mask = (posts_mod["published_at"] < d_utc) & (posts_mod["creator_id"].isin(altered_set))
        pre_sub = posts_mod[pre_mask]
        post_sub = posts_mod[~pre_mask]

        if not pre_sub.empty and len(altered_set) >= 3:
            alt_list = sorted(altered_set)
            b_set = set(alt_list[: max(1, len(alt_list) // 3)])
            g_set = set(alt_list[len(b_set) : len(b_set) + max(1, len(alt_list) // 3)])
            h_set = altered_set - b_set - g_set
            outside_pool = posts_mod[(posts_mod["published_at"] < d_utc) & (~posts_mod["creator_id"].isin(altered_set))]
            outside_cids = sorted(outside_pool["creator_id"].unique().tolist())

            mod_parts = [post_sub]
            for cid, grp in pre_sub.groupby("creator_id"):
                g = grp.sort_values("published_at").copy()
                if cid in b_set and len(g) >= 2:
                    t0 = g["published_at"].iloc[max(0, len(g) // 2 - 1)]
                    m = (g["published_at"] >= t0) & (g["published_at"] < t0 + pd.Timedelta(days=14))
                    if int(m.sum()) < 2:
                        m = g.index[-2:]
                    g.loc[m, "views"] = g.loc[m, "views"] * 5
                elif cid in g_set and len(g) >= 6:
                    del_len = max(2, len(g) // 3)
                    s_i = max(1, (len(g) - del_len) // 2)
                    keep = np.ones(len(g), dtype=bool)
                    keep[s_i : s_i + del_len] = False
                    g = g.iloc[keep].copy()
                elif cid in h_set and len(g) >= 5 and outside_cids:
                    donor = outside_cids[int(rng_corr.integers(0, len(outside_cids)))]
                    d_posts = outside_pool[outside_pool["creator_id"] == donor].sort_values("published_at").tail(5)
                    if len(d_posts) >= 5:
                        tail_idx = g.index[-5:]
                        for col in ("title", "description", "tags"):
                            if col in g.columns and col in d_posts.columns:
                                g.loc[tail_idx, col] = d_posts[col].to_numpy()
                mod_parts.append(g)
            posts_mod = pd.concat(mod_parts, ignore_index=True)

        cands_corr_with_ca, _ = _build_candidates_at_plan_date(
            posts_mod, creators_df, eval_d, brief, ii_model, ts_model, fixed_topics, auditor,
            use_trend_scout=True, use_auditor=True, use_usual_only=False,
        )
        res_corr = resolve_conflicts_deterministic(detect_agent_conflicts(cands_corr_with_ca))
        plan_with_ca = solve_spending_plan(cands_corr_with_ca, brief, plan_date=eval_d, disagreements=res_corr, use_auditor=True)
        plan_no_ca_corr = solve_spending_plan(cands_corr_with_ca, brief, plan_date=eval_d, disagreements=[], use_auditor=False)

        v_with = _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_with_ca.allocations], fut_map, corrupted_cids=altered_set)
        v_without = _score_plan_realized_views([(a.creator_id, a.posts) for a in plan_no_ca_corr.allocations], fut_map, corrupted_cids=altered_set)
        corrupted_totals["with_auditor"] += v_with
        corrupted_totals["without_auditor"] += v_without
        corrupted_per_date.append({"date": eval_d.isoformat(), "with_auditor": v_with, "without_auditor": v_without, "n_altered": len(altered_set)})

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "split_boundaries": {
            "collection_date": bounds.collection_date.isoformat(),
            "end_date": bounds.end_date.isoformat(),
            "final_test_start": bounds.final_test_start.isoformat(),
            "tuning_start": bounds.tuning_start.isoformat(),
            "n_unseen_creators": len(bounds.unseen_creator_ids),
            "n_fixed_topics": len(fixed_topics),
        },
        "influencer_intel": {
            "tuning_calibration": cal_stats,
            "seen_vs_usual": seen_vs_usual.__dict__,
            "unseen_vs_usual": unseen_vs_usual.__dict__,
            "unseen_3post": unseen_3post,
            "ranges": range_stats,
            "llm_200_baseline": llm_200,
        },
        "trend_scout": trend_results,
        "campaign_auditor": {
            "auditor_avg_caught_out_of_10": float(np.mean(auditor_totals)),
            "jump_baseline_avg_caught_out_of_10": float(np.mean(jump_totals)),
            "avg_caught_by_type": {k: v / 20.0 for k, v in by_type_sums.items()},
        },
        "spending_plan": {
            "per_date": plan_dates_report,
            "totals": totals,
            "corrupted_20pct_test": {
                "per_date": corrupted_per_date,
                "totals": corrupted_totals,
            },
        },
    }
    (artifacts_dir / "frozen_eval_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Save ready-to-serve snapshot for FastAPI Decision Memo UI
    with (artifacts_dir / "runtime_state.pkl").open("wb") as fh:
        pickle.dump(
            {
                "brief": brief,
                "candidates": latest_candidates,
                "initial_plan": latest_plan,
                "bundle": bundle,
            },
            fh,
        )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Spend It Right results & build runtime bundle.")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    bundle = run_reproduce(seed=args.seed)
    print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()
