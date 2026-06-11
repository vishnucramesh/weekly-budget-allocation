"""Tests for the clarification / HITL domain logic (src/clarify.py):
contradiction grouping, question assembly, and resolution semantics."""
from __future__ import annotations

from src import clarify
from src.schema import Campaign, ContradictionStub

CAMPAIGNS = [Campaign.model_validate(c) for c in [
    {"campaign_id": f"g{i}", "platform": "Google", "current_weekly_spend": 17000,
     "roas": roas, "4_week_roas_trend": "flat", "cpa": 20.0,
     "audience_saturation_signal": 0.2, "min_viable_spend": 3000,
     "platform_level_budget_cap": 85000}
    for i, roas in enumerate([8.0, 6.0, 4.0, 2.0, 1.0])
]]


def _stub(description, ids):
    return ContradictionStub(description=description, affected_campaign_ids=ids)


def test_group_contradictions_dedupes_by_tension():
    """An LLM scan often reports the same tension once per campaign; grouping
    collapses them so the human answers each distinct trade-off once."""
    groups = clarify.group_contradictions([
        _stub("'tiktok_prospecting_golf' cpa 65 > 50 but the brief says scale TikTok", ["g0"]),
        _stub("'tiktok_retargeting_hotel' cpa 55 violates the cpa rule but scale it", ["g1"]),
        _stub("top-3 ROAS winners are declining/saturated yet feed the winners", []),
    ], CAMPAIGNS)
    by_cat = {g["category"]: g for g in groups}
    assert set(by_cat) == {"cpa", "winners"}
    assert by_cat["cpa"]["affected_campaigns"] == ["g0", "g1"]   # merged
    assert len(by_cat["cpa"]["conflict_items"]) == 2
    assert by_cat["winners"]["affected_campaigns"], "heuristic affected-campaign fallback"


def test_group_contradictions_validates_ids():
    """Invalid campaign ids are dropped; empty/invalid falls back to heuristics."""
    groups = clarify.group_contradictions(
        [_stub("cpa rule vs scaling tiktok", ["g0", "not_real"])], CAMPAIGNS)
    assert groups[0]["affected_campaigns"] == ["g0"]


def test_assemble_questions_uses_model_options_else_template():
    groups = clarify.group_contradictions(
        [_stub("cpa rule vs scaling g0", ["g0"]),
         _stub("winners saturated", [])], CAMPAIGNS)
    # cpa group: model returns a good ResolutionSet; winners group: worker failed (None).
    resolution_sets = [
        {"question": "Scale g0 despite its CPA?",
         "options": [{"label": "Keep the rule (recommended)", "directive": "none"},
                     {"label": "Fund g0 to its minimum", "directive": "fund_min"}]},
        None,
    ]
    qs = clarify.assemble_questions(groups, resolution_sets)
    assert len(qs) == 2
    cpa = next(q for q in qs if q["category"] == "cpa")
    assert cpa["question"] == "Scale g0 despite its CPA?"        # model wording kept
    assert cpa["option_directives"] == ["none", "fund_min"]      # model directives kept
    winners = next(q for q in qs if q["category"] == "winners")
    assert len(winners["options"]) >= 2                          # template fallback
    assert winners["question"].endswith("?")


def test_answered_groups_resolve_and_reraises_are_filtered():
    """Answering a question resolves its whole conflict group; re-raised
    variants of a resolved tension are dropped while new tensions survive."""
    groups = clarify.group_contradictions([
        _stub("g0/g1 cpa > 50 but the brief says scale TikTok prospecting", ["g0", "g1"]),
        _stub("top-3 ROAS winners are saturated yet feed the winners", []),
    ], CAMPAIGNS)
    conflicts = [g["conflict_items"][0] for g in groups]
    qs = clarify.assemble_questions(groups, [None, None])  # template options
    answers = clarify.normalize_answers(qs, [
        {"question_id": qs[0]["id"], "answer": qs[0]["options"][0], "source": "option"},
        {"question_id": qs[1]["id"], "answer": "", "source": "skipped"},
    ])
    applied = clarify.apply_decisions(qs, answers, conflicts)

    assert applied["remaining_conflicts"] == [conflicts[1]], "answered group leaves the list"
    assert applied["resolved_categories"] == ["cpa"]
    fresh = clarify.filter_new_conflicts(
        ["the broader cpa tension remains for other TikTok campaigns",
         "Meta would exceed the 55% platform concentration cap"],
        applied["remaining_conflicts"], applied["resolved_categories"])
    assert fresh == ["Meta would exceed the 55% platform concentration cap"]


def test_custom_answers_map_to_directives():
    assert clarify.directive_from_custom("just pause it this week") == "pause"
    assert clarify.directive_from_custom("fund it to the minimum") == "fund_min"
    assert clarify.directive_from_custom("note this for the VP") == "none"
