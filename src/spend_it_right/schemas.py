"""Strict Pydantic schemas shared across ML, MILP planner, LLM, and API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CampaignBrief(BaseModel):
    """Structured representation of a plain-language brief."""

    brand: str
    goal: str
    audience_and_topics: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    budget_inr: int = 1_000_000
    min_creators: int = 4
    max_mega_creators: int = 2
    max_posts_per_creator: int = 3
    max_creator_budget_share: float = 0.35


class CreatorCandidate(BaseModel):
    """Pre-plan creator evaluation combined from the three agents."""

    creator_id: str
    creator_name: str
    follower_count: int
    price_per_post_inr: int
    band_name: str
    is_mega: bool
    usual_result: float
    fits_brief: bool
    brief_fit_reason: str
    # Predictions for k = 1, 2, 3 bought posts in the next 28 days
    expected_views_per_post: float
    low_views_per_post: float
    high_views_per_post: float
    # Delivery probability P(creator publishes >= k posts in next 28 days) for k=1,2,3
    delivery_probs: tuple[float, float, float]
    trend_score: float = 0.0
    matched_topics: list[str] = Field(default_factory=list)
    auditor_risk_score: float = 0.0
    auditor_flagged: bool = False
    auditor_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_interval(self) -> CreatorCandidate:
        if self.low_views_per_post > self.expected_views_per_post:
            raise ValueError("low_views_per_post cannot exceed expected_views_per_post")
        if self.expected_views_per_post > self.high_views_per_post:
            raise ValueError("expected_views_per_post cannot exceed high_views_per_post")
        return self


class DisagreementOption(BaseModel):
    """Deterministic policy choice pre-computed by Python for an agent conflict."""

    policy_id: Literal["exclude", "cap_1_post", "allow_with_penalty"]
    description: str
    impact_summary: str


class DisagreementRecord(BaseModel):
    """Recorded conflict between agents and how the system settled it."""

    creator_id: str
    creator_name: str
    conflict_summary: str
    agent_positions: dict[str, str]
    options: list[DisagreementOption]
    chosen_policy: Literal["exclude", "cap_1_post", "allow_with_penalty"]
    resolution_reason: str


class AllocationItem(BaseModel):
    """One selected creator in the spending plan."""

    creator_id: str
    creator_name: str
    band_name: str
    is_mega: bool
    posts: int
    price_per_post_inr: int
    total_spend_inr: int
    expected_views: float
    low_views: float
    high_views: float
    delivery_probability: float
    auditor_risk_score: float
    matched_topics: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class RejectedCandidate(BaseModel):
    """Strong candidate not chosen (or capped) and exact reason why."""

    creator_id: str
    creator_name: str
    band_name: str
    price_per_post_inr: int
    expected_views_per_post: float
    delivery_prob_1: float
    auditor_risk_score: float
    rejection_reason: str


class SensitivityNote(BaseModel):
    """What new information would change the current spending plan."""

    trigger: str
    detail: str


class PlanTelemetry(BaseModel):
    """Cost and latency telemetry reported on every plan (Page 6 & Page 9)."""

    llm_model: str
    input_tokens: int = 0
    output_tokens: int = 0
    llm_cost_usd: float = 0.0
    llm_cost_inr: float = 0.0
    solver_ms: float = 0.0
    total_latency_ms: float = 0.0


class SpendingPlan(BaseModel):
    """Complete auditable spending plan ready for manager Q&A and approval."""

    plan_date: datetime
    brief: CampaignBrief
    risk_aversion_lambda: float
    total_spend_inr: int
    remaining_budget_inr: int
    total_expected_views: float
    total_low_views: float
    total_high_views: float
    allocations: list[AllocationItem]
    rejected_candidates: list[RejectedCandidate]
    disagreements: list[DisagreementRecord] = Field(default_factory=list)
    what_would_change_plan: list[SensitivityNote]
    approved: bool = False
    approved_at: datetime | None = None
    telemetry: PlanTelemetry | None = None
