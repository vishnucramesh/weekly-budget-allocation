"""Tests for the LangGraph pipeline. No real endpoint: the three src.llm call
functions are monkeypatched to return canned schema objects."""
from __future__ import annotations

import json
from pathlib import Path

from langgraph.types import Command

import src.graph as G
from src import config
from src.schema import (BriefAnalysis, ContradictionStub, LLMDraft,
                        ResolutionOption, ResolutionSet)

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGNS = json.loads((ROOT / "campaigns.json").read_text())["campaigns"]

GOLF_CONFLICT = "scale tiktok_prospecting_golf regardless of ROAS, but its CPA $65 > $50"


def _stub_llm(monkeypatch, contradictions, options):
    monkeypatch.setattr(G.llm, "analyze", lambda c, b, t: BriefAnalysis(
        constraints=["hard: no scale-up if CPA > $50"], contradictions=contradictions))
    monkeypatch.setattr(G.llm, "resolve_one", lambda c, d, ids, t: ResolutionSet(
        question="How should we prioritise?", options=options))
    monkeypatch.setattr(G.llm, "draft_allocation",
                        lambda c, b, t, resolutions=None: LLMDraft(allocations=[], unresolved_conflicts=[]))


def _run(inputs, thread):
    graph = G.build_graph()
    cfg = {"configurable": {"thread_id": thread}}
    return graph, cfg, graph.invoke(inputs, cfg)


def test_baseline_when_analysis_unavailable(monkeypatch):
    """analyze returns None (endpoint down) -> no questions -> valid plan."""
    monkeypatch.setattr(G.llm, "analyze", lambda c, b, t: None)
    monkeypatch.setattr(G.llm, "draft_allocation", lambda c, b, t, resolutions=None: None)
    _, _, res = _run({"campaigns_raw": CAMPAIGNS, "brief": "x", "total_budget": 85000, "hitl": True}, "t-down")
    assert "__interrupt__" not in res
    assert res["plan"]["summary"]["total_allocated"] == config.settings.total_budget


def test_pause_then_resume_applies_decision(monkeypatch):
    """Clarify-then-allocate: the graph pauses BEFORE allocating, and a
    fund_min answer steers the plan with an operator note in the rationale."""
    _stub_llm(monkeypatch,
              [ContradictionStub(description=GOLF_CONFLICT,
                                 affected_campaign_ids=["tiktok_prospecting_golf"])],
              [ResolutionOption(label="Enforce the CPA rule (recommended)", directive="none"),
               ResolutionOption(label="Fund it to its min_viable_spend despite the CPA", directive="fund_min")])
    graph, cfg, res = _run(
        {"campaigns_raw": CAMPAIGNS, "brief": "x", "total_budget": 85000, "hitl": True}, "t-hitl")

    assert "__interrupt__" in res, "graph must pause for human review"
    assert "plan" not in res, "no allocation before the human answers"
    qs = res["__interrupt__"][0].value["clarifying_questions"]
    assert qs[0]["affected_campaigns"] == ["tiktok_prospecting_golf"]

    fund = next(o for o in qs[0]["options"] if "min_viable_spend" in o)
    final = graph.invoke(
        Command(resume=[{"question_id": qs[0]["id"], "answer": fund, "source": "option"}]), cfg)
    plan = final["plan"]
    spends = {a["campaign_id"]: a["recommended_spend"] for a in plan["allocations"]}
    golf_min = next(c["min_viable_spend"] for c in CAMPAIGNS
                    if c["campaign_id"] == "tiktok_prospecting_golf")
    assert spends["tiktok_prospecting_golf"] >= golf_min
    assert plan["summary"]["total_allocated"] == config.settings.total_budget
    golf = next(a for a in plan["allocations"] if a["campaign_id"] == "tiktok_prospecting_golf")
    assert "Operator decision applied (fund_min)" in golf["rationale"]
    assert plan["summary"]["unresolved_conflicts"] == []


def test_hitl_false_runs_straight_through(monkeypatch):
    """Evals path: hitl=False -> no interrupt, runs to a plan."""
    _stub_llm(monkeypatch,
              [ContradictionStub(description=GOLF_CONFLICT, affected_campaign_ids=["tiktok_prospecting_golf"])],
              [ResolutionOption(label="Keep the rule (recommended)", directive="none"),
               ResolutionOption(label="Fund despite CPA", directive="fund_min")])
    _, _, res = _run({"campaigns_raw": CAMPAIGNS, "brief": "x", "total_budget": 85000, "hitl": False}, "t-eval")
    assert "__interrupt__" not in res
    assert res["plan"]["summary"]["total_allocated"] == config.settings.total_budget


def test_duplicate_tensions_fan_out_once_per_group(monkeypatch):
    """Three CPA stubs collapse to one tension -> one question, one resolve call."""
    calls = {"n": 0}

    def counting_resolve(c, d, ids, t):
        calls["n"] += 1
        return ResolutionSet(question="?", options=[
            ResolutionOption(label="Keep the rule (recommended)", directive="none"),
            ResolutionOption(label="Fund despite CPA", directive="fund_min")])

    monkeypatch.setattr(G.llm, "analyze", lambda c, b, t: BriefAnalysis(constraints=[], contradictions=[
        ContradictionStub(description="tiktok_prospecting_golf cpa 65 > 50 vs scale TikTok", affected_campaign_ids=["tiktok_prospecting_golf"]),
        ContradictionStub(description="tiktok_retargeting_hotel cpa 55 vs scale TikTok", affected_campaign_ids=["tiktok_retargeting_hotel"]),
        ContradictionStub(description="google_display_kilo cpa 80 vs cpa rule", affected_campaign_ids=["google_display_kilo"]),
    ]))
    monkeypatch.setattr(G.llm, "resolve_one", counting_resolve)
    monkeypatch.setattr(G.llm, "draft_allocation", lambda c, b, t, resolutions=None: None)

    _, _, res = _run({"campaigns_raw": CAMPAIGNS, "brief": "x", "total_budget": 85000, "hitl": True}, "t-dup")
    qs = res["__interrupt__"][0].value["clarifying_questions"]
    assert len(qs) == 1 and calls["n"] == 1, "one fan-out call for one distinct tension"
    assert set(qs[0]["affected_campaigns"]) == {
        "tiktok_prospecting_golf", "tiktok_retargeting_hotel", "google_display_kilo"}
