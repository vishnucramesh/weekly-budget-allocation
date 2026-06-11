"""Clarification / human-in-the-loop domain logic — framework-agnostic.

Owns everything about turning unresolved conflicts into answerable questions
and turning the human's answers into allocator effects. Both entry points (the
CLI runner and the web strategist agent) are thin adapters over this module,
so HITL behaves identically in both.
"""
from __future__ import annotations

from typing import Any

from . import config
from .schema import Campaign


def conflict_category(conflict: str) -> str:
    """Which of the brief's known tensions a conflict belongs to. Used to group
    near-duplicate conflicts into ONE question and to suppress re-raised
    variants of an already-resolved tension."""
    text = conflict.lower()
    if "cpa" in text or "tiktok" in text:
        return "cpa"
    if "saturat" in text or "declin" in text or "top" in text or "winner" in text:
        return "winners"
    if "55%" in text or "cap" in text or "concentration" in text or "platform" in text:
        return "concentration"
    return "general"


# FALLBACK resolutions per tension, as (label, directive) — used only when the
# scan's model-generated options are missing or unusable. The directive is the
# allocator effect when the option is chosen:
# none | fund_min | allow_scale | hold_current | pause | relax_platform_cap.
# The CLI/UI always offers a free-text "other" answer on top of these.
CATEGORY_OPTIONS: dict[str, list[tuple[str, str]]] = {
    "cpa": [
        ("Enforce the CPA > $50 hard rule — keep the campaigns paused/capped (recommended)", "none"),
        ("Follow the brief's scaling mandate — fund them to min_viable_spend despite the CPA", "fund_min"),
        ("Defer: hold them at current spend this week and revisit once CPA improves", "hold_current"),
    ],
    "winners": [
        ("Honour opportunity cost — keep saturated/declining winners reduced (recommended)", "none"),
        ("Follow the brief — feed the top-ROAS winners despite saturation/decline", "allow_scale"),
        ("Compromise: hold the winners at their current spend this week", "hold_current"),
    ],
    "concentration": [
        ("Keep the 55% platform cap — accept lower short-term ROAS (recommended)", "none"),
        ("Relax the 55% cap for one week to follow the brief's consolidation push", "relax_platform_cap"),
        ("Rebalance: move the excess to the next-best campaigns on other platforms", "none"),
    ],
    "general": [
        ("Enforce the financial principle / hard rule — let the allocator decide (recommended)", "none"),
        ("Follow the brief's directive and relax the rule for the affected campaigns", "allow_scale"),
        ("Defer the decision — hold the affected campaigns at current spend this week", "hold_current"),
    ],
}

CATEGORY_HEADLINES = {
    "cpa": "The brief's hard rule 'do not scale any campaign with CPA > $50' clashes "
           "with its instruction to scale those campaigns anyway",
    "winners": "The brief says to feed the top-ROAS winners, but those winners are "
               "saturated or have a declining trend",
    "concentration": "The brief's consolidation push conflicts with the 55% platform "
                     "concentration cap",
    "general": "The brief contains related contradictions",
}


def affected_campaigns(conflict: str, campaigns: list[Campaign]) -> list[str]:
    """Which campaigns a conflict is about — explicit ids in the text first,
    then heuristics matching the brief's known tensions."""
    text = conflict.lower()
    hits = [c.campaign_id for c in campaigns if c.campaign_id.lower() in text]
    if hits:
        return hits
    if "tiktok" in text:
        tiktok = [c for c in campaigns if c.platform.lower() == "tiktok"]
        prospecting = [c for c in tiktok if "prospect" in (c.campaign_type or "").lower()]
        return [c.campaign_id for c in (prospecting or tiktok)]
    if "top" in text or "winner" in text:
        top = sorted(campaigns, key=lambda c: c.roas, reverse=True)[: config.settings.top_n_roas_to_feed]
        return [c.campaign_id for c in top]
    if "saturat" in text or "declin" in text:
        return [c.campaign_id for c in campaigns
                if c.audience_saturation_signal >= config.settings.saturation_scale_block
                or c.trend.value == "declining"]
    return []


def group_contradictions(stubs: list, campaigns: list[Campaign]) -> list[dict]:
    """Dedupe the analysis call's contradiction stubs into distinct tensions.

    An LLM often reports the same rule-vs-instruction clash once per campaign;
    grouping by category collapses those so the human answers each trade-off
    exactly once. `affected_campaign_ids` are validated against the real data
    (heuristic fallback when empty/invalid). Each group becomes one fan-out
    target: {category, conflict_items, affected_campaigns}.
    """
    valid_ids = {c.campaign_id for c in campaigns}
    groups: dict[str, dict] = {}
    order: list[str] = []
    for stub in stubs:
        category = conflict_category(stub.description)
        affected = [cid for cid in stub.affected_campaign_ids if cid in valid_ids]
        if not affected:
            affected = affected_campaigns(stub.description, campaigns)
        if category not in groups:
            groups[category] = {"category": category, "conflict_items": [], "affected_campaigns": []}
            order.append(category)
        g = groups[category]
        g["conflict_items"].append(stub.description)
        for cid in affected:
            if cid not in g["affected_campaigns"]:
                g["affected_campaigns"].append(cid)
    return [groups[c] for c in order]


def assemble_questions(groups: list[dict], resolution_sets: list) -> list[dict]:
    """Pair each grouped tension with its fan-out resolution (by index) to build
    the final clarifying questions. Each `resolution_set` is a dict
    {question, options:[{label, directive}]} (or None). The model writes the
    question + option labels; this layer only guarantees they are safe: >= 2
    options (else fall back to the category template; directives are already
    enum-validated by the schema). Falls back fully to templates when a worker
    returned nothing.
    """
    questions = []
    for i, (g, rs) in enumerate(zip(groups, resolution_sets), 1):
        category = g["category"]
        affected = g["affected_campaigns"]
        items = g["conflict_items"]
        rs_options = rs.get("options") if rs else None
        options = [(o["label"], o["directive"]) for o in rs_options] if rs_options else []
        if len(options) < 2:
            options = CATEGORY_OPTIONS[category]
        rs_question = (rs.get("question") or "").strip() if rs else ""
        question = rs_question or _fallback_question(category, items, affected)
        questions.append({
            "id": f"q{i}",
            "category": category,
            "conflict": items[0] if len(items) == 1 else " | ".join(items),
            "conflict_items": items,
            "question": question,
            "options": [label for label, _ in options],
            "option_directives": [directive for _, directive in options],
            "affected_campaigns": affected,
        })
    return questions


def _fallback_question(category: str, items: list[str], affected: list[str]) -> str:
    if len(items) == 1:
        return (f"The brief implies a contradiction: {items[0]} "
                "How should we prioritise — which rule wins here?")
    ids = ", ".join(affected) if affected else "several campaigns"
    return (f"{CATEGORY_HEADLINES[category]} ({ids}). How should we prioritise — "
            "which rule wins here?")


def normalize_answers(questions: list[dict], raw: Any) -> list[dict]:
    """Turn whatever the answer payload was into per-question decision records.

    Accepts the structured form ([{question_id, answer, source}]) as well as a
    plain positional list of strings, so any HITL consumer works.
    """
    by_id = {q["id"]: q for q in questions}
    items = raw if isinstance(raw, list) else [raw]
    # Items carrying a question_id answer THAT question, wherever they sit in
    # the list; bare strings remain positional.
    positional = list(items)
    keyed: dict[str, dict] = {}
    for item in items:
        if isinstance(item, dict) and item.get("question_id") in by_id:
            keyed[item["question_id"]] = item
            positional.remove(item)

    def infer_source(answer: str, q: dict) -> str:
        if not answer:
            return "skipped"
        return "option" if answer in q.get("options", []) else "custom"

    decisions = []
    for i, q in enumerate(questions):
        item = keyed.get(q["id"], positional[i] if i < len(positional) else None)
        if isinstance(item, dict):
            answer = str(item.get("answer", "") or "").strip()
            source = item.get("source") or infer_source(answer, q)
        else:
            answer = str(item or "").strip()
            source = infer_source(answer, q)
        if not answer:
            source = "skipped"
        decisions.append({
            "question_id": q["id"],
            "question": q["question"],
            "answer": answer,
            "source": source,
        })
    return decisions


def directive_from_custom(answer: str) -> str:
    """Best-effort mapping of a free-text answer to an allocator directive.
    Anything unrecognised stays advisory (recorded, but not machine-applied)."""
    t = answer.lower()
    if "pause" in t or "turn off" in t or "stop" in t or "kill" in t:
        return "pause"
    if "min" in t or "fund" in t:
        return "fund_min"
    if "scale" in t or "feed" in t or "increase" in t:
        return "allow_scale"
    if "hold" in t or "defer" in t or "keep" in t or "current" in t:
        return "hold_current"
    return "none"


def apply_decisions(
    questions: list[dict], decisions: list[dict], prior_conflicts: list[str]
) -> dict:
    """Translate the human's answers into allocator effects.

    Returns a dict with:
      decisions            — enriched with directive + applied_to (audit trail)
      overrides            — campaign_id -> directive for the allocator
      relax_platform_cap   — bool
      remaining_conflicts  — prior conflicts minus the resolved groups
      resolved_categories  — tensions the human ruled on (suppresses re-raises)
      log                  — human-readable lines describing what was applied
    """
    by_id = {q["id"]: q for q in questions}
    overrides: dict[str, str] = {}
    relax_cap = False
    enriched: list[dict] = []
    log: list[str] = []
    resolved_items: set[str] = set()
    resolved_categories: list[str] = []

    for d in decisions:
        q = by_id.get(d["question_id"])
        directive = "none"
        if q and d["source"] == "option":
            try:
                directive = q["option_directives"][q["options"].index(d["answer"])]
            except ValueError:
                directive = "none"
        elif q and d["source"] == "custom":
            directive = directive_from_custom(d["answer"])

        # An answered question resolves its whole conflict group, whatever the
        # directive — "enforce the hard rule" is a resolution, not an open item.
        if q and d["source"] != "skipped":
            resolved_items.update(q.get("conflict_items", [q.get("conflict", "")]))
            resolved_categories.append(q.get("category", "general"))

        affected = q.get("affected_campaigns", []) if q else []
        applied_to: list[str] = []
        if directive == "relax_platform_cap":
            relax_cap = True
            log.append(f"{d['question_id']}: 55% platform cap relaxed for this run")
        elif directive != "none" and affected:
            for cid in affected:
                overrides[cid] = directive
            applied_to = affected
            log.append(f"{d['question_id']}: {directive} -> {', '.join(affected)}")
        elif d["source"] != "skipped":
            log.append(f"{d['question_id']}: resolved by keeping the default rules"
                       if d["source"] == "option" else
                       f"{d['question_id']}: recorded as advisory (no machine-applicable effect)")
        enriched.append({**d, "directive": directive, "applied_to": applied_to})

    remaining = [c for c in prior_conflicts if c not in resolved_items]
    return {
        "decisions": enriched,
        "overrides": overrides,
        "relax_platform_cap": relax_cap,
        "remaining_conflicts": remaining,
        "resolved_categories": resolved_categories,
        "log": log or ["no human decisions to apply"],
    }


def resolution_lines(decisions: list[dict]) -> list[str]:
    """Human answers as binding context lines for the allocation prompt."""
    return [
        f"Conflict: {d['question']} Decision: {d['answer']}"
        for d in decisions
        if d.get("source") != "skipped" and d.get("answer")
    ]


def filter_new_conflicts(
    new: list[str], prior: list[str], resolved_categories: list[str]
) -> list[str]:
    """Genuinely NEW conflicts from a draft: drop duplicates and re-raised
    variants of tensions the human has already ruled on."""
    resolved = set(resolved_categories)
    return [c for c in new if c not in prior and conflict_category(c) not in resolved]
