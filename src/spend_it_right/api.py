"""FastAPI backend serving the Decision Memo UI, live MILP solver, and grounded Q&A."""

from __future__ import annotations

import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from spend_it_right.config import ARTIFACTS_DIR, PROJECT_ROOT, get_rate_card_band
from spend_it_right.disagreement import detect_agent_conflicts
from spend_it_right.llm_layer import GroundedLLMService, UsageCounter
from spend_it_right.planner import InfeasiblePlanError, solve_spending_plan
from spend_it_right.schemas import CampaignBrief, CreatorCandidate, SpendingPlan

load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Spend It Right — Live2.ai × EnCode")
WEB_DIR = Path(__file__).resolve().parent / "web"
ROOT_DIST_DIR = PROJECT_ROOT / "dist"
LEGACY_DIST_DIR = WEB_DIR / "dist"
DIST_DIR = ROOT_DIST_DIR if (ROOT_DIST_DIR / "index.html").exists() else LEGACY_DIST_DIR
WEB_INDEX = DIST_DIR / "index.html" if (DIST_DIR / "index.html").exists() else WEB_DIR / "index.html"

if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


class PlanRequest(BaseModel):
    brief: CampaignBrief
    risk_aversion_lambda: float = 0.35


class ChatRequest(BaseModel):
    message: str
    brief: CampaignBrief
    risk_aversion_lambda: float = 0.35


class ApproveRequest(BaseModel):
    plan: SpendingPlan


def _demo_fallback_candidates() -> tuple[CampaignBrief, list[CreatorCandidate]]:
    """Built-in demo candidate set used ONLY before raw data is fetched so UI runs cleanly."""
    brief = CampaignBrief(
        brand="Budget gaming headset (Demo Mode — run fetch_youtube.py for full dataset)",
        goal="Launch awareness",
        audience_and_topics=["gaming", "technology reviews", "headset"],
        avoid=["violent", "adult"],
        budget_inr=1_000_000,
    )
    specs = [
        ("yt_demo_1", "TechPulse Reviews", 1_350_000, 390_000, 290_000, 500_000, (0.94, 0.86, 0.72), 0.42, 0.15, False, []),
        ("yt_demo_2", "FragArena Esports", 1_100_000, 340_000, 220_000, 480_000, (0.90, 0.78, 0.60), 0.55, 2.95, True, ["Suspicious multi-post result spike (z=3.0)"]),
        ("yt_demo_3", "BudgetRig Lab", 420_000, 210_000, 175_000, 245_000, (0.96, 0.90, 0.82), 0.68, 0.22, False, []),
        ("yt_demo_4", "AudioNerd India", 165_000, 112_000, 96_000, 128_000, (0.95, 0.88, 0.78), 0.51, 0.18, False, []),
        ("yt_demo_5", "IndieFPS Clips", 140_000, 112_000, 42_000, 195_000, (0.68, 0.48, 0.30), 0.38, 1.90, True, ["Large unexplained posting history gap (z=2.1)"]),
        ("yt_demo_6", "Keycap & Desk", 82_000, 88_000, 74_000, 102_000, (0.97, 0.92, 0.85), 0.44, 0.12, False, []),
        ("yt_demo_7", "CampusTech Daily", 32_000, 36_000, 30_000, 42_000, (0.98, 0.94, 0.88), 0.61, 0.10, False, []),
        ("yt_demo_8", "PixelBenchmarks", 8_500, 18_000, 14_500, 21_500, (0.96, 0.90, 0.80), 0.30, 0.14, False, []),
    ]
    cands: list[CreatorCandidate] = []
    for cid, name, subs, exp_v, low_v, high_v, deliv, ts, risk, flagged, flags in specs:
        band, price = get_rate_card_band(subs)
        cands.append(
            CreatorCandidate(
                creator_id=cid,
                creator_name=name,
                follower_count=subs,
                price_per_post_inr=price,
                band_name=band,
                is_mega=subs >= 1_000_000,
                usual_result=exp_v * 0.91,
                fits_brief=True,
                brief_fit_reason="Matched gaming & technology reviews",
                expected_views_per_post=exp_v,
                low_views_per_post=low_v,
                high_views_per_post=high_v,
                delivery_probs=deliv,
                trend_score=ts,
                matched_topics=["gaming", "headset", "technology reviews"],
                auditor_risk_score=risk,
                auditor_flagged=flagged,
                auditor_flags=flags,
            )
        )
    return brief, cands


def _load_runtime() -> tuple[CampaignBrief, list[CreatorCandidate], dict | None]:
    rt_path = ARTIFACTS_DIR / "runtime_state.pkl"
    if rt_path.exists():
        with rt_path.open("rb") as fh:
            data = pickle.load(fh)
        return data["brief"], data["candidates"], data.get("bundle")
    brief, cands = _demo_fallback_candidates()
    return brief, cands, None


def _build_plan_with_llm(
    brief: CampaignBrief,
    candidates: list[CreatorCandidate],
    risk_lambda: float,
    llm: GroundedLLMService,
) -> SpendingPlan:
    t_start = time.perf_counter()
    usage = UsageCounter()
    conflicts = detect_agent_conflicts(candidates)
    records = llm.settle_disagreements(conflicts, brief, usage)
    plan = solve_spending_plan(
        candidates=candidates,
        brief=brief,
        risk_aversion_lambda=risk_lambda,
        disagreements=records,
    )
    total_ms = (time.perf_counter() - t_start) * 1000.0
    solver_ms = plan.telemetry.solver_ms if plan.telemetry else 0.0
    plan = plan.model_copy(update={"telemetry": usage.to_telemetry(solver_ms=solver_ms, total_ms=total_ms)})
    return plan


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    target = DIST_DIR / "index.html" if (DIST_DIR / "index.html").exists() else WEB_DIR / "index.html"
    return target.read_text(encoding="utf-8")


@app.get("/api/init")
def get_init_state() -> dict:
    brief, cands, bundle = _load_runtime()
    llm = GroundedLLMService()
    plan = _build_plan_with_llm(brief, cands, risk_lambda=0.35, llm=llm)
    return {
        "brief": brief.model_dump(),
        "plan": plan.model_dump(),
        "candidates": [c.model_dump() for c in cands],
        "mode": "trained_dataset" if bundle is not None else "demo_preview",
        "live_llm_enabled": llm.is_live_llm_enabled,
        "eval_summary": bundle,
    }


@app.post("/api/plan")
def compute_plan(req: PlanRequest) -> dict:
    _, cands, _ = _load_runtime()
    llm = GroundedLLMService()
    try:
        plan = _build_plan_with_llm(req.brief, cands, risk_lambda=req.risk_aversion_lambda, llm=llm)
        return {"plan": plan.model_dump(), "candidates": [c.model_dump() for c in cands]}
    except InfeasiblePlanError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/chat")
def manager_chat(req: ChatRequest) -> dict:
    t_start = time.perf_counter()
    _, cands, _ = _load_runtime()
    llm = GroundedLLMService()
    usage = UsageCounter()

    patch = llm.parse_message_to_patch(req.message, req.brief, usage)
    updated_brief = req.brief.model_copy(
        update={
            k: v
            for k, v in patch.model_dump(exclude={"intent"}).items()
            if v is not None
        }
    )

    try:
        conflicts = detect_agent_conflicts(cands)
        records = llm.settle_disagreements(conflicts, updated_brief, usage)
        plan = solve_spending_plan(
            candidates=cands,
            brief=updated_brief,
            risk_aversion_lambda=req.risk_aversion_lambda,
            disagreements=records,
        )
    except InfeasiblePlanError as exc:
        return {
            "reply": f"Cannot apply that change because the constraints become infeasible: {exc}",
            "brief": req.brief.model_dump(),
            "plan": None,
            "plan_updated": False,
        }

    answer = llm.answer_manager_question(req.message, plan, cands, usage)
    total_ms = (time.perf_counter() - t_start) * 1000.0
    solver_ms = plan.telemetry.solver_ms if plan.telemetry else 0.0
    plan = plan.model_copy(update={"telemetry": usage.to_telemetry(solver_ms=solver_ms, total_ms=total_ms)})
    return {
        "reply": answer,
        "brief": updated_brief.model_dump(),
        "plan": plan.model_dump(),
        "candidates": [c.model_dump() for c in cands],
        "plan_updated": updated_brief != req.brief,
    }


@app.post("/api/approve")
def approve_plan(req: ApproveRequest) -> dict:
    approved = req.plan.model_copy(
        update={"approved": True, "approved_at": datetime.now(timezone.utc)}
    )
    return {"plan": approved.model_dump()}
