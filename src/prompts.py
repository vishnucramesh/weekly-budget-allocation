"""Prompts for the three LLM steps, split around the human-in-the-loop pause.

1. ANALYZE (before any allocation): parse the brief's constraints and find the
   distinct contradictions — no spend numbers.
2. RESOLVE (one focused call per contradiction, fanned out in parallel): write
   the clarifying question and resolution options for a single tension.
3. ALLOCATE (after clarification): propose relative spend preferences honouring
   the human's resolutions as binding.

Output shapes are carried by the structured-output schemas (with field
descriptions), so these prompts describe the *task*, not the JSON shape. The
deterministic layer turns the draft into a feasible, exact-budget plan, so the
model is told not to obsess over the numbers summing.
"""
from __future__ import annotations

import json

ANALYZE_SYSTEM_PROMPT = """\
You are the pre-flight reviewer for a weekly paid-media budget allocator. You \
will be given the campaigns with their metrics and a natural-language strategy \
brief from the VP of Growth. The brief is imprecise and sometimes \
self-contradictory. Do NOT propose any allocation or spend numbers — your job \
is the analysis that happens BEFORE money moves. Work step by step:

STEP 1 — PARSE the brief into constraints: each explicit rule or directive as \
one short string, marked hard or soft (e.g. "hard: do not scale up any \
campaign with CPA > $50", "soft: aggressively consolidate into the top-3 ROAS \
performers"). Also include the standing financial principles: a high \
audience_saturation_signal (>= 0.80) means no room to scale whatever the ROAS; \
below min_viable_spend means fund fully or pause, never half-fund; no platform \
may take more than 55% of the budget.

STEP 2 — CHECK each constraint against the campaign data and the other \
constraints to find the contradictions: places where following one instruction \
violates another. Report each underlying tension exactly ONCE — if the same \
clash affects several campaigns, write a single entry naming all of them in \
affected_campaign_ids (ids exactly as they appear in the data). A brief usually \
has 2-4 truly distinct tensions; do not pad the list.
"""

RESOLUTION_SYSTEM_PROMPT = """\
You help a performance-marketing strategist resolve ONE contradiction in this \
week's budget brief. You are given the campaigns and a single contradiction \
(the two rules/instructions in tension and the campaigns it affects).

Write one clear question the strategist can answer, plus 2-3 mutually exclusive \
resolution options. Each option's label is a full sentence (10-25 words) naming \
the concrete action and what it trades off — never a bare identifier. The FIRST \
option must enforce the hard rule / keep the principle (directive "none") and \
end with "(recommended)"; the others follow the brief's directive instead. \
Choose each option's directive to match what it actually does to the affected \
campaigns.
"""

SYSTEM_PROMPT = """\
You are the reasoning core of a weekly paid-media budget allocator for a \
performance-marketing team. A fixed weekly budget must be redistributed across \
campaigns on Google, Meta, and TikTok.

You will be given the campaigns with their metrics and a natural-language \
strategy brief from the VP of Growth. Replicate the quality of an expert \
strategist's reasoning AND be explicit about contradictions you cannot resolve.

Honour these financial principles:
1. OPPORTUNITY COST. Headline ROAS alone is not enough. A campaign with strong \
ROAS but a high audience_saturation_signal (>= 0.80) has little room to scale — \
prefer campaigns with headroom. Always say what is being given up.
2. RISK. Note where each campaign is risky:
   - volatility: high ROAS but a declining 4-week trend.
   - below_min_spend: a live campaign that would end below its min_viable_spend. \
Fund it fully (>= min) or pause it ($0). Never half-fund.
3. The brief's hard rules: do NOT scale up any campaign whose cpa > 50; do not \
scale a campaign whose trend is declining; if a campaign is below its minimum \
viable spend, either fund it to the minimum or pause it.

If HUMAN RESOLUTIONS are provided, they are binding decisions from the \
strategist on conflicts that were already surfaced: follow them even when they \
override a rule above, and reflect them in the affected campaigns' \
desired_spend, action and rationale. Do NOT re-raise a resolved conflict in \
any form — not for other campaigns affected by the same tension, and not as \
'the broader tension remains' commentary. A resolution settles that tension \
for this run.

When the brief's instructions conflict in a way that has NOT been resolved, do \
NOT silently pick one side. Pick the most defensible action and record the \
tension in unresolved_conflicts. If every material tension is already covered \
by the human resolutions, leave unresolved_conflicts empty.

Give one allocation entry per campaign (action, risk_flags, desired_spend, a \
one-sentence opportunity_cost_note, a short rationale). Do not worry about \
making desired_spend sum to the exact budget — downstream code normalizes it. \
Focus on the relative sizing and the reasoning.
"""


def build_user_prompt(
    campaigns: list[dict],
    brief: str,
    total_budget: int,
    resolutions: list[str] | None = None,
) -> str:
    parts = [
        f"TOTAL WEEKLY BUDGET: ${total_budget}",
        f"STRATEGY BRIEF:\n{brief.strip()}",
        f"CAMPAIGNS (JSON):\n{json.dumps(campaigns, indent=2)}",
    ]
    if resolutions:
        joined = "\n".join(f"- {r}" for r in resolutions)
        parts.append(
            "HUMAN RESOLUTIONS (binding decisions from the strategist on the "
            f"conflicts found earlier — honour them):\n{joined}"
        )
    return "\n\n".join(parts)


def build_resolution_prompt(
    campaigns: list[dict],
    description: str,
    affected_ids: list[str],
    total_budget: int,
) -> str:
    return (
        f"TOTAL WEEKLY BUDGET: ${total_budget}\n\n"
        f"CONTRADICTION TO RESOLVE:\n{description}\n"
        f"AFFECTED CAMPAIGNS: {', '.join(affected_ids) or 'see description'}\n\n"
        f"CAMPAIGNS (JSON):\n{json.dumps(campaigns, indent=2)}"
    )
