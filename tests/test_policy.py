"""Unit tests for the deterministic policy layer.

These run with NO LLM. They prove that the deterministic core alone reproduces
the three historical eval cases (actions + flags within tolerance) and that the
hard invariants always hold.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config, policy
from src.schema import Campaign

ROOT = Path(__file__).resolve().parents[1]
EVAL_CASES = json.loads((ROOT / "historical_eval_cases.json").read_text())
CAMPAIGNS = json.loads((ROOT / "campaigns.json").read_text())["campaigns"]

TOL = 0.10  # +/-10% allocation tolerance, per the task


def _campaigns(raw: list[dict]) -> list[Campaign]:
    return [Campaign.model_validate(c) for c in raw]


def _within_tol(got: int, truth: int) -> bool:
    if truth == 0:
        return got == 0
    return abs(got - truth) <= TOL * truth


# --------------------------------------------------------------------------- #
# Pure-metric tests
# --------------------------------------------------------------------------- #
def test_hhi_even_split_two_campaigns():
    assert policy.compute_hhi({"a": 42500, "b": 42500}) == pytest.approx(0.5, abs=1e-3)


def test_hhi_full_concentration():
    assert policy.compute_hhi({"a": 85000, "b": 0}) == pytest.approx(1.0, abs=1e-3)


def test_action_mapping():
    assert policy.decide_action(100, 0).value == "pause"
    assert policy.decide_action(100, 150).value == "scale"
    assert policy.decide_action(100, 50).value == "reduce"
    assert policy.decide_action(100, 100).value == "hold"


# --------------------------------------------------------------------------- #
# Hard invariants on the real 12-campaign data
# --------------------------------------------------------------------------- #
def test_main_allocation_is_valid():
    campaigns = _campaigns(CAMPAIGNS)
    spends = policy.allocate(campaigns)
    policy.assert_valid(campaigns, spends)  # raises if any invariant breaks
    assert sum(spends.values()) == config.settings.total_budget


def test_normalization_fixes_a_bad_llm_sum():
    """A draft that sums to far more than 85k must be corrected to exactly 85k."""
    campaigns = _campaigns(CAMPAIGNS)
    bad_draft = {c.campaign_id: 99999 for c in campaigns}  # wildly over budget
    spends = policy.enforce_constraints(campaigns, bad_draft)
    assert sum(spends.values()) == config.settings.total_budget
    policy.assert_valid(campaigns, spends)


# --------------------------------------------------------------------------- #
# The three historical eval cases — deterministic baseline must reproduce them
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", EVAL_CASES, ids=lambda c: c["eval_case_id"])
def test_eval_case(case):
    campaigns = _campaigns(case["input_campaigns"])
    spends = policy.allocate(campaigns)
    flags = policy.attach_flags(campaigns, spends)
    truth = case["ground_truth_output"]

    # Hard budget constraint.
    assert sum(spends.values()) == case["total_budget"]

    for cid, gt in truth.items():
        # Allocation accuracy within +/-10%.
        assert _within_tol(spends[cid], gt["target_spend"]), (
            f"{cid}: got {spends[cid]}, truth {gt['target_spend']}"
        )
        # Action agreement.
        current = next(c.current_weekly_spend for c in campaigns if c.campaign_id == cid)
        assert policy.decide_action(current, spends[cid]).value == gt["action"], (
            f"{cid}: action mismatch"
        )
        # Risk-flag recall: every ground-truth flag must be caught.
        assert set(gt["expected_risk_flags"]).issubset(set(flags[cid])), (
            f"{cid}: missing flags. got {flags[cid]}, expected {gt['expected_risk_flags']}"
        )
