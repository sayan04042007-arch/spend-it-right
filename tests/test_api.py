"""End-to-end FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from spend_it_right.api import app


def test_vercel_api_entrypoint_imports() -> None:
    import importlib.util
    from pathlib import Path

    ep_path = Path(__file__).resolve().parents[1] / "api" / "index.py"
    spec = importlib.util.spec_from_file_location("vercel_api_index", ep_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    client = TestClient(mod.app)
    resp = client.get("/api/init")
    assert resp.status_code == 200
    assert len(resp.json()["candidates"]) >= 8


def test_fastapi_decision_memo_flow() -> None:
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Spend It Right" in home.text
    assert "/assets/" in home.text

    init_resp = client.get("/api/init")
    assert init_resp.status_code == 200
    payload = init_resp.json()
    assert len(payload["candidates"]) >= 8
    brief = payload["brief"]
    plan = payload["plan"]
    assert plan["total_spend_inr"] <= brief["budget_inr"]
    assert len(plan["allocations"]) >= 4
    assert len(plan["disagreements"]) >= 1

    # Live manager chat edit: cut budget to ₹6,00,000
    chat_resp = client.post(
        "/api/chat",
        json={
            "message": "Cut the budget to ₹6,00,000",
            "brief": brief,
            "risk_aversion_lambda": 0.35,
        },
    )
    assert chat_resp.status_code == 200
    cdata = chat_resp.json()
    assert cdata["plan_updated"] is True
    assert cdata["brief"]["budget_inr"] == 600_000
    assert cdata["plan"]["total_spend_inr"] <= 600_000
    assert sum(1 for a in cdata["plan"]["allocations"] if a["is_mega"]) == 0

    # Approve plan
    app_resp = client.post("/api/approve", json={"plan": cdata["plan"]})
    assert app_resp.status_code == 200
    assert app_resp.json()["plan"]["approved"] is True

    # Infeasible budget returns structured 422
    bad_brief = {**brief, "budget_inr": 5_000}
    bad_resp = client.post(
        "/api/plan",
        json={"brief": bad_brief, "risk_aversion_lambda": 0.35},
    )
    assert bad_resp.status_code == 422
