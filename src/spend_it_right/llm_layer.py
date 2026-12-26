"""Grounded LLM layer (Gemini 2.5 Flash + deterministic fallback + cost telemetry)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from spend_it_right.disagreement import resolve_conflicts_deterministic
from spend_it_right.grounding import verify_grounded_numbers
from spend_it_right.schemas import (
    CampaignBrief,
    CreatorCandidate,
    DisagreementRecord,
    PlanTelemetry,
    SpendingPlan,
)

# Gemini 2.5 Flash pricing (USD per 1M tokens) configurable via env if Google updates rates
DEFAULT_INPUT_USD_PER_1M = 0.30
DEFAULT_OUTPUT_USD_PER_1M = 2.50
DEFAULT_USD_TO_INR = 85.0


class BriefPatch(BaseModel):
    """Structured extraction from plain-language brief or manager edit instruction."""

    brand: str | None = None
    goal: str | None = None
    audience_and_topics: list[str] | None = None
    avoid: list[str] | None = None
    budget_inr: int | None = None
    min_creators: int | None = None
    max_mega_creators: int | None = None
    max_posts_per_creator: int | None = None
    max_creator_budget_share: float | None = None
    intent: Literal["new_brief", "update_limits", "question_only"] = "question_only"


class ArbiterDecision(BaseModel):
    """Structured policy choice for a single agent disagreement."""

    creator_id: str
    chosen_policy: Literal["exclude", "cap_1_post", "allow_with_penalty"]
    resolution_reason: str = Field(max_length=320)


class ArbiterBatch(BaseModel):
    decisions: list[ArbiterDecision]


@dataclass
class UsageCounter:
    input_tokens: int = 0
    output_tokens: int = 0
    model_name: str = "deterministic-fallback"

    def add(self, inp: int, out: int, model_name: str) -> None:
        self.input_tokens += inp
        self.output_tokens += out
        self.model_name = model_name

    def to_telemetry(self, solver_ms: float, total_ms: float) -> PlanTelemetry:
        in_rate = float(os.getenv("GEMINI_INPUT_USD_PER_1M", DEFAULT_INPUT_USD_PER_1M))
        out_rate = float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", DEFAULT_OUTPUT_USD_PER_1M))
        fx = float(os.getenv("USD_TO_INR", DEFAULT_USD_TO_INR))
        cost_usd = (self.input_tokens / 1_000_000.0) * in_rate + (
            self.output_tokens / 1_000_000.0
        ) * out_rate
        return PlanTelemetry(
            llm_model=self.model_name,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            llm_cost_usd=round(cost_usd, 6),
            llm_cost_inr=round(cost_usd * fx, 4),
            solver_ms=round(solver_ms, 2),
            total_latency_ms=round(total_ms, 2),
        )


def _parse_indian_currency_inr(text: str) -> int | None:
    """Deterministic fallback parser for phrases like '₹6,00,000', '6 lakh', '10L'."""
    m_lakh = re.search(r"(?:₹\s*)?(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|L)\b", text, re.IGNORECASE)
    if m_lakh:
        return int(round(float(m_lakh.group(1)) * 100_000))
    m_k = re.search(r"(?:₹\s*)?(\d+(?:\.\d+)?)\s*[kK]\b", text)
    if m_k:
        return int(round(float(m_k.group(1)) * 1_000))
    m_raw = re.search(r"₹\s*([\d,]+)", text)
    if m_raw:
        return int(m_raw.group(1).replace(",", ""))
    m_plain = re.search(r"budget\s*(?:to|=|of)?\s*([\d,]{4,})", text, re.IGNORECASE)
    if m_plain:
        return int(m_plain.group(1).replace(",", ""))
    return None


def deterministic_parse_patch(text: str, current_brief: CampaignBrief | None = None) -> BriefPatch:
    """Reliable regex/rule fallback for budget & limit commands."""
    lower = text.lower()
    patch_kwargs: dict[str, Any] = {}

    if any(kw in lower for kw in ("budget", "cut", "reduce", "increase", "₹", "lakh", "lac")):
        parsed_budget = _parse_indian_currency_inr(text)
        if parsed_budget is not None and parsed_budget >= 1_000:
            patch_kwargs["budget_inr"] = parsed_budget

    m_posts = re.search(r"max(?:imum)?\s*(\d+)\s*posts?\s*(?:per|from|each)?", lower)
    if m_posts:
        patch_kwargs["max_posts_per_creator"] = int(m_posts.group(1))

    m_min_c = re.search(r"(?:at least|min(?:imum)?)\s*(\d+)\s*creators?", lower)
    if m_min_c:
        patch_kwargs["min_creators"] = int(m_min_c.group(1))

    m_mega = re.search(r"(?:no more than|max(?:imum)?)\s*(\d+)\s*(?:mega|1m|1,000,000)", lower)
    if m_mega:
        patch_kwargs["max_mega_creators"] = int(m_mega.group(1))

    m_share = re.search(r"(?:no more than|max(?:imum)?)\s*(\d+(?:\.\d+)?)\s*%\s*(?:of budget|per creator)?", lower)
    if m_share:
        patch_kwargs["max_creator_budget_share"] = float(m_share.group(1)) / 100.0

    m_avoid = re.search(r"avoid\s+([^.;\n]+)", lower)
    if m_avoid and current_brief is not None:
        new_avoid = [x.strip() for x in m_avoid.group(1).split(",") if x.strip()]
        merged = list(dict.fromkeys([*current_brief.avoid, *new_avoid]))
        patch_kwargs["avoid"] = merged

    if patch_kwargs:
        return BriefPatch(intent="update_limits", **patch_kwargs)
    return BriefPatch(intent="question_only")


class GroundedLLMService:
    """Handles brief parsing, disagreement arbitration, and grounded manager Q&A."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._client = None
        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def is_live_llm_enabled(self) -> bool:
        return self._client is not None

    def _extract_usage(self, response: Any) -> tuple[int, int]:
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return 0, 0
        inp = int(getattr(meta, "prompt_token_count", 0) or 0)
        out = int(getattr(meta, "candidates_token_count", 0) or 0)
        return inp, out

    def parse_message_to_patch(
        self,
        message: str,
        current_brief: CampaignBrief,
        usage: UsageCounter,
    ) -> BriefPatch:
        """Turn plain-language brief or manager change request into structured BriefPatch."""
        fallback = deterministic_parse_patch(message, current_brief)
        if not self._client:
            return fallback

        from google.genai import types  # type: ignore

        prompt = (
            "You convert a brand manager's message into a structured update to a campaign brief.\n"
            "Current brief JSON:\n"
            f"{current_brief.model_dump_json()}\n\n"
            "User message:\n"
            f"{message}\n\n"
            "Rules:\n"
            "- Only populate fields explicitly requested or changed.\n"
            "- Convert Indian currency (e.g. '₹6,00,000' -> 600000, '8 lakh' -> 800000).\n"
            "- If the user asks a question without requesting a parameter change, set intent='question_only'."
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=BriefPatch,
                ),
            )
            inp, out = self._extract_usage(resp)
            usage.add(inp, out, self.model_name)
            parsed = BriefPatch.model_validate_json(resp.text)
            # Ensure deterministic currency/limit regex overrides if LLM missed explicit numbers
            if fallback.budget_inr is not None and parsed.budget_inr is None:
                parsed.budget_inr = fallback.budget_inr
                parsed.intent = "update_limits"
            return parsed
        except Exception:
            return fallback

    def settle_disagreements(
        self,
        conflicts: list[dict],
        brief: CampaignBrief,
        usage: UsageCounter,
    ) -> list[DisagreementRecord]:
        """Use LLM arbiter to choose among pre-computed policies; fallback deterministically if needed."""
        if not conflicts:
            return []
        det = resolve_conflicts_deterministic(conflicts)
        if not self._client:
            return det

        from google.genai import types  # type: ignore

        payload = []
        for item in conflicts:
            c: CreatorCandidate = item["candidate"]
            payload.append(
                {
                    "creator_id": c.creator_id,
                    "creator_name": c.creator_name,
                    "price_per_post_inr": c.price_per_post_inr,
                    "conflict_summary": item["conflict_summary"],
                    "agent_positions": item["agent_positions"],
                    "options": [o.model_dump() for o in item["options"]],
                }
            )

        prompt = (
            "You are the planner arbiter settling conflicts between Trend Scout, Influencer Intel, and Campaign Auditor.\n"
            f"Campaign brief: {brief.model_dump_json()}\n"
            "For each conflict, pick exactly one policy_id ('exclude', 'cap_1_post', or 'allow_with_penalty') "
            "and write a concise resolution_reason citing ONLY numbers present in the conflict JSON.\n\n"
            f"Conflicts:\n{json.dumps(payload, indent=2)}"
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=ArbiterBatch,
                ),
            )
            inp, out = self._extract_usage(resp)
            usage.add(inp, out, self.model_name)
            batch = ArbiterBatch.model_validate_json(resp.text)
            by_id = {d.creator_id: d for d in batch.decisions}

            records: list[DisagreementRecord] = []
            for base_rec in det:
                picked = by_id.get(base_rec.creator_id)
                if picked is None:
                    records.append(base_rec)
                else:
                    records.append(
                        base_rec.model_copy(
                            update={
                                "chosen_policy": picked.chosen_policy,
                                "resolution_reason": picked.resolution_reason,
                            }
                        )
                    )
            return records
        except Exception:
            return det

    def answer_manager_question(
        self,
        question: str,
        plan: SpendingPlan,
        candidates: list[CreatorCandidate],
        usage: UsageCounter,
    ) -> str:
        """Answer manager Q&A using ONLY grounded numbers, enforced by verify_grounded_numbers()."""
        det_answer = self._deterministic_qa_fallback(question, plan, candidates)
        if not self._client:
            return det_answer

        from google.genai import types  # type: ignore

        context_json = json.dumps(
            {
                "plan_summary": {
                    "budget_inr": plan.brief.budget_inr,
                    "total_spend_inr": plan.total_spend_inr,
                    "remaining_budget_inr": plan.remaining_budget_inr,
                    "total_expected_views": round(plan.total_expected_views, 1),
                    "total_low_views": round(plan.total_low_views, 1),
                    "total_high_views": round(plan.total_high_views, 1),
                    "risk_aversion_lambda": plan.risk_aversion_lambda,
                },
                "allocations": [a.model_dump() for a in plan.allocations],
                "rejected_candidates": [r.model_dump() for r in plan.rejected_candidates],
                "disagreements": [d.model_dump() for d in plan.disagreements],
                "what_would_change_plan": [s.model_dump() for s in plan.what_would_change_plan],
            },
            indent=2,
        )

        system_rules = (
            "You are a factual assistant to a brand's social media manager.\n"
            "STRICT RULE: Never invent, estimate, or extrapolate ANY number, percentage, currency, or view count.\n"
            "Every single numeric figure you write MUST appear verbatim in the JSON below.\n"
            "Note: Past posts suggest what may work; they do not prove what will. "
            "Do not claim audience demographics not present in the JSON.\n\n"
            f"DATA:\n{context_json}"
        )

        try:
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=f"{system_rules}\n\nManager question: {question}",
                config=types.GenerateContentConfig(temperature=0.1),
            )
            inp, out = self._extract_usage(resp)
            usage.add(inp, out, self.model_name)
            text = (resp.text or "").strip()
            chk = verify_grounded_numbers(text, plan, candidates)
            if chk.is_grounded and text:
                return text

            # One repair attempt naming the exact ungrounded tokens
            repair_prompt = (
                f"{system_rules}\n\nYour previous draft contained ungrounded numbers: {chk.ungrounded_tokens}.\n"
                f"Rewrite your answer to '{question}' using ONLY exact numbers from DATA."
            )
            resp2 = self._client.models.generate_content(
                model=self.model_name,
                contents=repair_prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            inp2, out2 = self._extract_usage(resp2)
            usage.add(inp2, out2, self.model_name)
            text2 = (resp2.text or "").strip()
            if verify_grounded_numbers(text2, plan, candidates).is_grounded and text2:
                return text2
            return det_answer
        except Exception:
            return det_answer

    @staticmethod
    def _deterministic_qa_fallback(
        question: str,
        plan: SpendingPlan,
        candidates: list[CreatorCandidate],
    ) -> str:
        """100%-grounded fallback answer if LLM key is missing or fails verification."""
        q_lower = question.lower()
        for rej in plan.rejected_candidates:
            if rej.creator_name.lower() in q_lower or rej.creator_id.lower() in q_lower:
                return (
                    f"{rej.creator_name} was not selected. Reason: {rej.rejection_reason}. "
                    f"Rate card price is ₹{rej.price_per_post_inr:,}/post with expected "
                    f"{int(round(rej.expected_views_per_post)):,} views/post and "
                    f"{rej.delivery_prob_1 * 100:.0f}% 1-post delivery probability."
                )
        for alloc in plan.allocations:
            if alloc.creator_name.lower() in q_lower or alloc.creator_id.lower() in q_lower:
                return (
                    f"{alloc.creator_name} is allocated {alloc.posts} post(s) at ₹{alloc.total_spend_inr:,} "
                    f"(₹{alloc.price_per_post_inr:,}/post), expecting {int(round(alloc.expected_views)):,} views "
                    f"(range {int(round(alloc.low_views)):,}–{int(round(alloc.high_views)):,}) "
                    f"with {alloc.delivery_probability * 100:.0f}% 28-day delivery probability."
                )
        return (
            f"The plan allocates ₹{plan.total_spend_inr:,} across {len(plan.allocations)} creators "
            f"(₹{plan.remaining_budget_inr:,} unspent of ₹{plan.brief.budget_inr:,}), projecting "
            f"{int(round(plan.total_expected_views)):,} expected views "
            f"(80% range {int(round(plan.total_low_views)):,}–{int(round(plan.total_high_views)):,}). "
            f"Top rejected candidate: {plan.rejected_candidates[0].creator_name} "
            f"({plan.rejected_candidates[0].rejection_reason})."
            if plan.rejected_candidates
            else f"The plan allocates ₹{plan.total_spend_inr:,} across {len(plan.allocations)} creators."
        )
