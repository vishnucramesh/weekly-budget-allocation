"""Final plan assembly — framework-agnostic.

Builds the output-contract `AllocationPlan` from the allocator's results plus
whatever prose the LLM contributed, annotating campaign rationales with the
operator decisions that steered them. `baseline_plan` is the fully
deterministic path (no LLM) used as the fallback and as the eval harness's
reproducible system-under-test.
"""
from __future__ import annotations

from typing import Optional

from . import config, policy
from .schema import Allocation, AllocationPlan, Campaign, Summary


def baseline_plan(
    campaigns_raw: list[dict],
    total_budget: Optional[int] = None,
    overrides: Optional[dict[str, str]] = None,
    relax_cap: bool = False,
) -> dict:
    """Fully deterministic plan (no LLM) — the fallback path and the
    reproducible system-under-test for the eval harness."""
    campaigns = [Campaign.model_validate(c) for c in campaigns_raw]
    spends = policy.allocate(campaigns, overrides or {}, relax_cap)
    flags = policy.attach_flags(campaigns, spends)
    hhi = policy.compute_hhi(spends)
    warning = hhi > config.settings.hhi_warning_threshold
    alternative = policy.diversified_allocate(campaigns, overrides or {}, relax_cap) if warning else None
    plan = build_plan(campaigns=campaigns, spends=spends, flags=flags,
                      hhi=hhi, concentration_warning=warning, alternative=alternative)
    return plan.model_dump(mode="json")


def fallback_opportunity_note(c: Campaign, action: str) -> str:
    if c.audience_saturation_signal >= config.settings.saturation_scale_block:
        return (f"High saturation ({c.audience_saturation_signal:.2f}): extra spend yields "
                f"diminishing returns despite ROAS {c.roas}; budget better used on campaigns with headroom.")
    if action == "scale":
        return (f"Low saturation ({c.audience_saturation_signal:.2f}) leaves headroom; "
                f"funding here is preferred over saturated higher-ROAS campaigns.")
    return f"Trade-off weighed against ROAS {c.roas}, trend {c.trend.value}, saturation {c.audience_saturation_signal:.2f}."


def build_plan(
    campaigns: list[Campaign],
    spends: dict[str, int],
    flags: dict[str, list],
    notes: Optional[dict[str, dict[str, str]]] = None,
    hhi: Optional[float] = None,
    concentration_warning: Optional[bool] = None,
    alternative: Optional[dict[str, int]] = None,
    unresolved_conflicts: Optional[list[str]] = None,
    clarifying_questions: Optional[list[dict]] = None,
    human_decisions: Optional[list[dict]] = None,
) -> AllocationPlan:
    notes = notes or {}
    human_decisions = human_decisions or []
    hhi = hhi if hhi is not None else policy.compute_hhi(spends)
    if concentration_warning is None:
        concentration_warning = hhi > config.settings.hhi_warning_threshold

    # Campaigns whose allocation was steered by a human decision get an explicit
    # operator note in their rationale — the audit trail at the campaign level.
    decision_for: dict[str, dict] = {}
    for d in human_decisions:
        for cid in d.get("applied_to", []):
            decision_for[cid] = d

    allocations = []
    for c in campaigns:
        cid = c.campaign_id
        final = spends[cid]
        action = policy.decide_action(c.current_weekly_spend, final)
        note = notes.get(cid, {})
        rationale = note.get("rationale") or f"{action.value} to {final} based on ROAS {c.roas}, trend {c.trend.value}."
        if cid in decision_for:
            d = decision_for[cid]
            rationale = (f"{rationale.rstrip('.')}. Operator decision applied "
                         f"({d['directive']}): \"{d['answer']}\"")
        allocations.append(
            Allocation(
                campaign_id=cid,
                recommended_spend=final,
                delta_vs_current=final - c.current_weekly_spend,
                action=action,
                opportunity_cost_note=note.get("opportunity_cost_note") or fallback_opportunity_note(c, action.value),
                risk_flags=flags[cid],
                rationale=rationale,
            )
        )

    summary = Summary(
        concentration_score=hhi,
        concentration_warning=concentration_warning,
        alternative_diversified_allocation=alternative,
        total_allocated=sum(spends.values()),
        unresolved_conflicts=unresolved_conflicts or [],
        clarifying_questions=clarifying_questions or [],
        human_decisions=human_decisions,
    )
    return AllocationPlan(allocations=allocations, summary=summary)
