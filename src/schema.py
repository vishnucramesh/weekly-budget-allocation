"""Pydantic models: inputs, the structured output contract, and the schemas
the agents fill.

Inputs are deliberately lenient: `campaigns.json` carries the full metric set,
but `historical_eval_cases.json` uses a *simplified* schema (no cpa /
conversion_volume / campaign_type). Optional fields let the same models parse
both, and the policy layer simply skips rules whose inputs are absent.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, Field


class Trend(str, Enum):
    rising = "rising"
    flat = "flat"
    declining = "declining"


class Action(str, Enum):
    scale = "scale"
    hold = "hold"
    reduce = "reduce"
    pause = "pause"


# The three risk flags the task enumerates. Kept as a closed set so recall
# scoring in the eval harness compares apples to apples.
RiskFlag = Literal["volatility", "platform_concentration", "below_min_spend"]


class Campaign(BaseModel):
    """One campaign. Full shape from campaigns.json; subset from eval cases."""

    campaign_id: str
    platform: str
    current_weekly_spend: int
    roas: float
    min_viable_spend: int
    audience_saturation_signal: float = Field(ge=0.0, le=1.0)
    platform_level_budget_cap: int
    # Field name in the data is "4_week_roas_trend" (not a valid identifier).
    trend: Trend = Field(alias="4_week_roas_trend")

    # Present only in campaigns.json, absent in the simplified eval cases.
    campaign_type: Optional[str] = None
    cpa: Optional[float] = None
    conversion_volume: Optional[int] = None

    model_config = {"populate_by_name": True}


class Allocation(BaseModel):
    campaign_id: str
    recommended_spend: int
    delta_vs_current: int
    action: Action
    opportunity_cost_note: str
    risk_flags: list[RiskFlag] = Field(default_factory=list)
    rationale: str


class ClarifyingQuestion(BaseModel):
    """A human-in-the-loop question generated from one unresolved conflict.

    Carries concrete selectable resolutions; the UI/CLI always allows a
    free-text "other" answer on top of these.
    """

    id: str
    conflict: str                                  # the contradiction(s) it stems from
    question: str
    category: str = "general"                      # cpa | winners | concentration | general
    options: list[str] = Field(default_factory=list)
    affected_campaigns: list[str] = Field(default_factory=list)


class HumanDecision(BaseModel):
    """The human's answer to one clarifying question (HITL audit trail).

    `directive` is the allocator effect derived from the answer and
    `applied_to` the campaigns it changed — empty when the answer was advisory.
    """

    question_id: str
    question: str
    answer: str
    source: Literal["option", "custom", "skipped"]
    directive: str = "none"
    applied_to: list[str] = Field(default_factory=list)


class Summary(BaseModel):
    concentration_score: float                     # HHI of the proposed allocation
    concentration_warning: bool
    alternative_diversified_allocation: Optional[dict[str, int]] = None
    total_allocated: int                           # MUST equal 85000
    unresolved_conflicts: list[str] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    human_decisions: list[HumanDecision] = Field(default_factory=list)


class AllocationPlan(BaseModel):
    allocations: list[Allocation]
    summary: Summary


# --------------------------------------------------------------------------- #
# Schemas the agents fill (validated by Pydantic AI structured output)
# --------------------------------------------------------------------------- #
Directive = Literal["none", "fund_min", "allow_scale", "hold_current", "pause",
                    "relax_platform_cap"]


class ResolutionOption(BaseModel):
    """One selectable resolution for a contradiction. The label is the model's
    wording; the directive is the machine effect the allocator applies."""

    label: str = Field(description="Full-sentence option the strategist reads, naming the action and its trade-off.")
    directive: Directive = Field(
        "none",
        description=(
            "Allocator effect for the affected campaigns: "
            "'none' enforce the hard rules / let the allocator decide; "
            "'fund_min' fund them to min_viable_spend despite a blocking rule; "
            "'allow_scale' exempt them from the scale-up gates (CPA/trend/saturation); "
            "'hold_current' pin them at their current weekly spend; "
            "'pause' force them to $0; "
            "'relax_platform_cap' lift the 55% platform cap for this run."
        ),
    )


class ContradictionStub(BaseModel):
    """One distinct tension found by the analysis call (no question/options yet).
    Resolution options are generated later, one focused call per tension."""

    description: str = Field(description="The contradiction: the two rules/instructions in tension and why.")
    affected_campaign_ids: list[str] = Field(
        default_factory=list,
        description="campaign_ids this tension applies to, exactly as in the data.",
    )


class BriefAnalysis(BaseModel):
    """Output of the analysis call (pre-allocation): the brief parsed step by
    step — its explicit constraints, then the distinct contradictions."""

    constraints: list[str] = Field(default_factory=list)
    contradictions: list[ContradictionStub] = Field(default_factory=list)


class ResolutionSet(BaseModel):
    """Output of one fan-out worker: the clarifying question and resolution
    options for a single contradiction."""

    question: str = Field(description="One question a strategist can answer to resolve the tension.")
    options: list[ResolutionOption] = Field(default_factory=list)


class DraftAllocation(BaseModel):
    campaign_id: str = Field(description="The campaign_id this entry refers to.")
    desired_spend: float = Field(0.0, description="Preferred weekly spend; approximate is fine, downstream code normalizes.")
    action: Optional[str] = Field(None, description="One of: scale, hold, reduce, pause.")
    risk_flags: list[str] = Field(default_factory=list, description="Subset of: volatility, platform_concentration, below_min_spend.")
    opportunity_cost_note: str = Field("", description="One sentence on what is traded off.")
    rationale: str = Field("", description="One or two sentences justifying the action.")


class LLMDraft(BaseModel):
    """Draft allocation proposed by the reasoning model (pre-enforcement)."""

    model_config = {"populate_by_name": True}

    # Accept the canonical key plus common singular/synonym variants small models emit.
    allocations: list[DraftAllocation] = Field(
        default_factory=list,
        validation_alias=AliasChoices("allocations", "allocation", "campaigns"),
    )
    unresolved_conflicts: list[str] = Field(
        default_factory=list,
        description="Each contradiction in the brief that could not be cleanly resolved.",
    )
