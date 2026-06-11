"""The LangGraph pipeline — orchestration only; every guarantee lives in the
framework-agnostic core (`policy`, `clarify`, `planning`).

    analyze ─(Send fan-out, 1 per tension)─► resolve ─► assemble
    assemble ─(conflicts & hitl)─► human_review[interrupt] ─► allocate
             └────────────────(else)──────────────────────► allocate
    allocate ─► concentration ─(HHI>0.25)─► build_alternative ─► finalize

The shape makes the load-bearing rule structural: no allocation node is
reachable until the human has resolved the brief's contradictions. Each LLM
node degrades to the deterministic baseline on failure, so the graph always
reaches `finalize` with a valid, exact-budget plan.
"""
from __future__ import annotations

import operator
import sys
from typing import Annotated, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import clarify, config, llm, planning, policy
from .schema import Campaign


class State(TypedDict, total=False):
    # inputs
    campaigns_raw: list[dict]
    brief: str
    total_budget: int
    hitl: bool
    # working
    constraints: list[str]
    groups: list[dict]
    resolutions: Annotated[list, operator.add]   # collected from the fan-out workers
    questions: list[dict]
    conflicts: list[str]
    human_decisions: list[dict]
    overrides: dict[str, str]
    relax_platform_cap: bool
    resolved_categories: list[str]
    spends: dict[str, int]
    flags: dict[str, list]
    notes: dict[str, dict[str, str]]
    hhi: float
    warning: bool
    alternative: Optional[dict[str, int]]
    # output
    plan: dict


def _log(msg: str) -> None:
    print(f"  ▸ {msg}", file=sys.stderr, flush=True)


def analyze(state: State) -> dict:
    """LLM #1: parse constraints + find distinct contradictions (no numbers)."""
    campaigns = [Campaign.model_validate(c) for c in state["campaigns_raw"]]
    _log("analyzing the brief for contradictions… (calling the model)")
    result = llm.analyze(state["campaigns_raw"], state["brief"], state["total_budget"])
    if result is None:
        _log("analysis unavailable -> deterministic baseline")
        return {"constraints": [], "groups": [], "conflicts": []}
    for c in result.constraints:
        _log(f"constraint: {c}")
    groups = clarify.group_contradictions(result.contradictions, campaigns)
    _log(f"analysis: {len(result.constraints)} constraints, "
         f"{len(result.contradictions)} contradictions -> {len(groups)} distinct tensions")
    return {"constraints": result.constraints, "groups": groups,
            "conflicts": [g["conflict_items"][0] for g in groups]}


def fan_out(state: State):
    """Conditional edge: one parallel `resolve` worker per distinct tension.

    Only generate resolution options when a human will actually see them
    (`hitl`). With `hitl=False` (evals) skip the fan-out entirely and go
    straight to allocation — generating options nobody answers is pure waste.
    """
    groups = state.get("groups") or []
    if not groups or not state.get("hitl"):
        return "assemble"
    _log(f"generating resolution options for {len(groups)} tension(s)… (parallel model calls)")
    return [Send("resolve", {"campaigns_raw": state["campaigns_raw"],
                             "total_budget": state["total_budget"], "group": g})
            for g in groups]


def resolve(state: dict) -> dict:
    """Fan-out worker: question + options for ONE contradiction (parallel).
    `state` is the Send payload, not the full graph state."""
    g = state["group"]
    rs = llm.resolve_one(state["campaigns_raw"], " | ".join(g["conflict_items"]),
                         g["affected_campaigns"], state["total_budget"])
    n = len(rs.options) if rs else 0
    _log(f"resolved tension '{g['category']}' ({n} options)")
    # Pair the worker's result back with its group so order survives the
    # fan-out; store a plain dict (not the pydantic model) so the checkpointer
    # serializes it cleanly.
    return {"resolutions": [{"group": g, "set": rs.model_dump() if rs else None}]}


def assemble(state: State) -> dict:
    """Build the clarifying questions from the groups + fan-out results."""
    pairs = state.get("resolutions") or []
    if pairs:
        groups = [p["group"] for p in pairs]
        sets = [p["set"] for p in pairs]
    else:
        groups, sets = [], []
    questions = clarify.assemble_questions(groups, sets)
    if questions:
        _log(f"{len(questions)} clarifying questions assembled")
    return {"questions": questions}


def route_after_assemble(state: State) -> str:
    if state.get("questions") and state.get("hitl"):
        return "human_review"
    return "allocate"


def human_review(state: State) -> dict:
    """HITL pause — happens BEFORE any allocation exists."""
    questions = state["questions"]
    answers = interrupt({"clarifying_questions": questions})
    decisions = clarify.normalize_answers(questions, answers)
    applied = clarify.apply_decisions(questions, decisions, state.get("conflicts", []))
    for line in applied["log"]:
        _log(line)
    return {
        "human_decisions": applied["decisions"],
        "overrides": applied["overrides"],
        "relax_platform_cap": applied["relax_platform_cap"],
        "conflicts": applied["remaining_conflicts"],
        "resolved_categories": applied["resolved_categories"],
    }


def allocate(state: State) -> dict:
    """LLM #last: draft allocation (resolutions binding) -> deterministic
    enforcement to exactly the budget, honouring human overrides."""
    campaigns = [Campaign.model_validate(c) for c in state["campaigns_raw"]]
    decisions = state.get("human_decisions", [])
    overrides = state.get("overrides", {})
    relax_cap = state.get("relax_platform_cap", False)
    conflicts = state.get("conflicts", [])
    resolved = state.get("resolved_categories", [])

    notes: dict[str, dict[str, str]] = {}
    desired: Optional[dict[str, float]] = None
    resolutions = clarify.resolution_lines(decisions)
    _log("allocating the budget… (calling the model)")
    draft = llm.draft_allocation(state["campaigns_raw"], state["brief"],
                                 state["total_budget"], resolutions or None)
    if draft is not None:
        desired = {a.campaign_id: a.desired_spend for a in draft.allocations}
        notes = {a.campaign_id: {"opportunity_cost_note": a.opportunity_cost_note,
                                 "rationale": a.rationale} for a in draft.allocations}
        conflicts = conflicts + clarify.filter_new_conflicts(
            draft.unresolved_conflicts, conflicts, resolved)
        _log(f"draft received ({len(draft.allocations)} campaigns, "
             f"{len(resolutions)} resolutions honoured)")
    else:
        _log("allocation draft unavailable -> deterministic baseline")

    if desired and any(v > 0 for v in desired.values()):
        spends = policy.enforce_constraints(campaigns, desired, overrides, relax_cap)
    else:
        spends = policy.allocate(campaigns, overrides, relax_cap)
    flags = policy.attach_flags(campaigns, spends)
    _log(f"constraints enforced; total=${sum(spends.values())}")
    return {"spends": spends, "flags": flags, "notes": notes, "conflicts": conflicts}


def concentration(state: State) -> dict:
    spends = state["spends"]
    hhi = policy.compute_hhi(spends)
    warning = hhi > config.settings.hhi_warning_threshold
    _log(f"HHI={hhi} warning={warning}")
    return {"hhi": hhi, "warning": warning}


def route_after_concentration(state: State) -> str:
    return "build_alternative" if state["warning"] else "finalize"


def build_alternative(state: State) -> dict:
    campaigns = [Campaign.model_validate(c) for c in state["campaigns_raw"]]
    alt = policy.diversified_allocate(campaigns, state.get("overrides", {}),
                                      state.get("relax_platform_cap", False))
    return {"alternative": alt}


def finalize(state: State) -> dict:
    campaigns = [Campaign.model_validate(c) for c in state["campaigns_raw"]]
    plan = planning.build_plan(
        campaigns=campaigns, spends=state["spends"], flags=state["flags"],
        notes=state.get("notes", {}), hhi=state["hhi"],
        concentration_warning=state["warning"], alternative=state.get("alternative"),
        unresolved_conflicts=state.get("conflicts", []),
        clarifying_questions=state.get("questions", []),
        human_decisions=state.get("human_decisions", []),
    )
    _log("plan finalised")
    return {"plan": plan.model_dump(mode="json")}


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("analyze", analyze)
    g.add_node("resolve", resolve)
    g.add_node("assemble", assemble)
    g.add_node("human_review", human_review)
    g.add_node("allocate", allocate)
    g.add_node("concentration", concentration)
    g.add_node("build_alternative", build_alternative)
    g.add_node("finalize", finalize)

    g.add_edge(START, "analyze")
    g.add_conditional_edges("analyze", fan_out, ["resolve", "assemble"])
    g.add_edge("resolve", "assemble")
    g.add_conditional_edges("assemble", route_after_assemble, ["human_review", "allocate"])
    g.add_edge("human_review", "allocate")
    g.add_edge("allocate", "concentration")
    g.add_conditional_edges("concentration", route_after_concentration,
                            ["build_alternative", "finalize"])
    g.add_edge("build_alternative", "finalize")
    g.add_edge("finalize", END)
    # MemorySaver is required for interrupt()/resume.
    return g.compile(checkpointer=checkpointer or MemorySaver())
