"""Deterministic policy layer — the arbiter.

This module owns every hard guarantee. It never calls an LLM. Given campaigns
(and optionally a set of *desired* spends proposed by the LLM), it produces a
final integer allocation that is guaranteed to:

  * sum to exactly TOTAL_BUDGET,
  * keep every campaign at $0 or >= its min_viable_spend (never half-funded),
  * respect each platform's budget cap and the 55% concentration cap
    (the latter only when more than one platform is fundable — a single
    fundable platform unavoidably takes 100%, matching eval case 1),

and then attaches the three risk flags and the scale/hold/reduce/pause action.

`allocate()` runs the whole thing from scratch using a transparent weighting
(the baseline / fallback). `enforce_constraints()` does the same but seeded with
the LLM's desired spends, so the LLM drives the judgement and this layer only
enforces feasibility — including Stretch Goal 1's deterministic normalization.
"""
from __future__ import annotations

import statistics
from typing import Iterable, Optional

from . import config
from .schema import Action, Campaign, RiskFlag


# --------------------------------------------------------------------------- #
# Pure metrics
# --------------------------------------------------------------------------- #
def compute_hhi(spends: dict[str, int], total: Optional[int] = None) -> float:
    """Herfindahl-Hirschman Index: sum of squared spend shares."""
    total = total if total is not None else sum(spends.values())
    if total <= 0:
        return 0.0
    return round(sum((s / total) ** 2 for s in spends.values()), 4)


def platform_totals(campaigns: list[Campaign], spends: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in campaigns:
        out[c.platform] = out.get(c.platform, 0) + spends.get(c.campaign_id, 0)
    return out


def decide_action(current: int, final: int) -> Action:
    if final == 0:
        return Action.pause
    if final > current:
        return Action.scale
    if final < current:
        return Action.reduce
    return Action.hold


# --------------------------------------------------------------------------- #
# Weighting + active-set selection
# --------------------------------------------------------------------------- #
def scale_weight(c: Campaign) -> float:
    """Transparent desirability score for the baseline allocator."""
    trend_mult = config.settings.trend_multiplier.get(c.trend.value, 1.0)
    sat_factor = max(0.0, 1.0 - config.settings.saturation_penalty_k * c.audience_saturation_signal)
    return c.roas * trend_mult * sat_factor


def _blocked_from_scale_up(c: Campaign) -> bool:
    """The brief's hard 'do not scale up' gates: CPA cap, declining trend,
    and (opportunity cost) a saturated audience. Such a campaign may hold or be
    reduced, but its spend must never exceed its current level."""
    if c.cpa is not None and c.cpa > config.settings.max_cpa_for_scale:
        return True
    if c.trend.value == "declining":
        return True
    if c.audience_saturation_signal >= config.settings.saturation_scale_block:
        return True
    return False


def _deserves_funding(c: Campaign, median_roas: float) -> bool:
    """May a campaign currently *below* its min be funded up to min?

    Funding a below-min campaign up to its floor is itself a scale-up, so the
    same gates as any scale-up apply: CPA cap, no declining trend, not saturated.
    We also require it to be at least median quality, else pausing it to free
    budget for stronger campaigns is the better move (matches eval case 1).
    """
    if c.cpa is not None and c.cpa > config.settings.max_cpa_for_scale:
        return False
    if c.trend.value == "declining":
        return False
    if c.audience_saturation_signal >= config.settings.saturation_scale_block:
        return False
    return c.roas >= median_roas


# --------------------------------------------------------------------------- #
# Constrained allocation
# --------------------------------------------------------------------------- #
def _water_fill(
    weights: dict[str, float],
    lower: dict[str, float],
    upper: dict[str, float],
    total: float,
) -> dict[str, float]:
    """Distribute `total` across ids proportional to weights, within [lower, upper]."""
    ids = list(weights)
    alloc = {i: lower[i] for i in ids}
    remaining = total - sum(alloc.values())
    if remaining <= 1e-9:
        return alloc

    active = [i for i in ids if upper[i] - alloc[i] > 1e-9 and weights[i] > 0]
    for _ in range(100):
        if remaining <= 1e-9 or not active:
            break
        wsum = sum(weights[i] for i in active)
        if wsum <= 0:
            break
        for i in list(active):
            give = min(remaining * weights[i] / wsum, upper[i] - alloc[i])
            alloc[i] += give
        remaining = total - sum(alloc.values())
        active = [i for i in active if upper[i] - alloc[i] > 1e-9]
    # Any rounding crumbs go to the first campaign with headroom.
    if remaining > 1e-9:
        for i in ids:
            if upper[i] - alloc[i] > 1e-9:
                alloc[i] += remaining
                break
    return alloc


def _largest_remainder_round(alloc: dict[str, float], total: int) -> dict[str, int]:
    """Round floats to ints that sum to exactly `total` (largest-remainder method)."""
    floored = {i: int(v) for i, v in alloc.items()}
    deficit = total - sum(floored.values())
    # Distribute the remaining units to the largest fractional parts.
    remainders = sorted(alloc, key=lambda i: alloc[i] - floored[i], reverse=True)
    for i in remainders[: max(0, deficit)]:
        floored[i] += 1
    # If we somehow over-allocated (deficit < 0), trim from smallest remainders.
    if deficit < 0:
        for i in remainders[deficit:]:
            floored[i] -= 1
    return floored


def _platform_cap(
    platform: str, campaigns: list[Campaign], active_platform_count: int, relax: bool = False
) -> float:
    """Tighter of the explicit per-platform cap and the 55% concentration cap.

    If only one platform is fundable, the 55% cap is infeasible (it would strand
    budget), so it is relaxed and only the explicit cap applies — this is exactly
    the eval-case-1 situation where one campaign legitimately takes the whole budget.
    A human can also relax the 55% cap explicitly via a HITL decision (`relax`).
    """
    explicit = min(
        (c.platform_level_budget_cap for c in campaigns if c.platform == platform),
        default=config.settings.total_budget,
    )
    if active_platform_count <= 1 or relax:
        return float(explicit)
    return float(min(explicit, config.settings.platform_concentration_cap * config.settings.total_budget))


def _constrained_allocate(
    campaigns: list[Campaign],
    weights: dict[str, float],
    overrides: Optional[dict[str, str]] = None,
    relax_platform_cap: bool = False,
) -> tuple[dict[str, int], set[str]]:
    """Core allocator shared by the baseline and the LLM-draft corrector.

    `overrides` carries human-in-the-loop decisions, per campaign_id:
      * "pause"        — force to $0 regardless of weight,
      * "fund_min"     — fund it (>= min_viable_spend) even if the gates say no,
      * "allow_scale"  — exempt it from the scale-up gates (CPA/trend/saturation),
      * "hold_current" — pin it at its current weekly spend.
    `relax_platform_cap` lifts the 55% concentration cap for this run (the
    explicit per-platform budget caps still apply).

    Returns (integer spends summing to TOTAL_BUDGET, set of ids paused due to
    the below-min fund-or-pause rule).
    """
    overrides = overrides or {}
    budget = config.settings.total_budget
    median_roas = statistics.median([c.roas for c in campaigns]) if campaigns else 0.0
    by_id = {c.campaign_id: c for c in campaigns}

    # 1. Active set + the fund-or-pause decision for below-min campaigns.
    active: list[str] = []
    paused_below_min: set[str] = set()
    for c in campaigns:
        cid = c.campaign_id
        ov = overrides.get(cid)
        if ov == "pause":
            continue  # human said pause — force $0
        if ov in ("fund_min", "allow_scale", "hold_current"):
            active.append(cid)  # human decision trumps the gates
            continue
        w = weights.get(cid, 0.0)
        if w <= 0:
            continue  # explicitly paused upstream
        if c.current_weekly_spend < c.min_viable_spend and not _deserves_funding(c, median_roas):
            paused_below_min.add(cid)
            continue
        active.append(cid)

    if not active:
        return {c.campaign_id: 0 for c in campaigns}, paused_below_min

    # 2. Floors (min viable; current spend for human-pinned campaigns) and
    #    feasibility: drop weakest if floors exceed budget. Human-overridden
    #    campaigns are dropped only after every non-overridden one.
    floors = {
        cid: float(by_id[cid].current_weekly_spend) if overrides.get(cid) == "hold_current"
        else float(by_id[cid].min_viable_spend)
        for cid in active
    }
    while sum(floors.values()) > budget and len(active) > 1:
        weakest = min(active, key=lambda i: (i in overrides, weights.get(i, 0.0)))
        active.remove(weakest)
        floors.pop(weakest)
        paused_below_min.add(weakest)

    active_platform_count = len({by_id[cid].platform for cid in active})

    # 3. Per-campaign upper bounds. Campaigns blocked from scaling up are capped
    #    at their current spend (hard rule). If that makes the budget unspendable,
    #    relax the soft cap (the exact-budget constraint wins) — a tension the
    #    conflict layer surfaces separately.
    upper: dict[str, float] = {}
    for cid in active:
        c = by_id[cid]
        ov = overrides.get(cid)
        if ov == "hold_current":
            upper[cid] = max(floors[cid], float(c.current_weekly_spend))
        elif ov in ("fund_min", "allow_scale"):
            upper[cid] = float(budget)
        elif _blocked_from_scale_up(c):
            upper[cid] = max(floors[cid], float(c.current_weekly_spend))
        else:
            upper[cid] = float(budget)
    if sum(upper.values()) < budget:
        upper = {cid: float(budget) for cid in active}

    w_active = {cid: weights.get(cid, 0.0) for cid in active}
    alloc = _water_fill(w_active, floors, upper, budget)

    for _ in range(50):
        over = False
        for platform in {by_id[cid].platform for cid in active}:
            members = [cid for cid in active if by_id[cid].platform == platform]
            tot = sum(alloc[cid] for cid in members)
            cap = _platform_cap(platform, campaigns, active_platform_count, relax=relax_platform_cap)
            if tot > cap + 1e-6:
                over = True
                scale = cap / tot if tot > 0 else 0.0
                for cid in members:
                    upper[cid] = max(floors[cid], min(upper[cid], alloc[cid] * scale))
        if not over:
            break
        alloc = _water_fill(w_active, floors, upper, budget)

    # 4. Integer rounding to an exact sum.
    spends = {c.campaign_id: 0 for c in campaigns}
    spends.update(_largest_remainder_round(alloc, budget))
    return spends, paused_below_min


# --------------------------------------------------------------------------- #
# Risk flags
# --------------------------------------------------------------------------- #
def compute_risk_flags(
    c: Campaign,
    final_spend: int,
    platform_share: float,
    active_platform_count: int,
) -> list[RiskFlag]:
    flags: list[RiskFlag] = []

    # volatility: high ROAS but a declining 4-week trend.
    if c.roas >= config.settings.high_roas_floor and c.trend.value == "declining":
        flags.append("volatility")

    # platform_concentration: this platform is at/above the 55% cap, and a
    # diversified alternative existed (more than one platform was fundable).
    if active_platform_count > 1 and platform_share >= config.settings.platform_concentration_cap - 1e-6:
        flags.append("platform_concentration")

    # below_min_spend: a live campaign that ends below its min (incl. paused to $0).
    if c.current_weekly_spend > 0 and final_spend < c.min_viable_spend:
        flags.append("below_min_spend")

    return flags


def attach_flags(
    campaigns: list[Campaign], spends: dict[str, int]
) -> dict[str, list[RiskFlag]]:
    totals = platform_totals(campaigns, spends)
    active_platform_count = len({c.platform for c in campaigns if spends.get(c.campaign_id, 0) > 0})
    out: dict[str, list[RiskFlag]] = {}
    for c in campaigns:
        share = totals[c.platform] / config.settings.total_budget
        out[c.campaign_id] = compute_risk_flags(
            c, spends.get(c.campaign_id, 0), share, active_platform_count
        )
    return out


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def allocate(
    campaigns: list[Campaign],
    overrides: Optional[dict[str, str]] = None,
    relax_platform_cap: bool = False,
) -> dict[str, int]:
    """From-scratch deterministic allocation (baseline + fallback)."""
    weights = {c.campaign_id: scale_weight(c) for c in campaigns}
    spends, _ = _constrained_allocate(campaigns, weights, overrides, relax_platform_cap)
    return spends


def diversified_allocate(
    campaigns: list[Campaign],
    overrides: Optional[dict[str, str]] = None,
    relax_platform_cap: bool = False,
) -> dict[str, int]:
    """A feasible alternative allocation with HHI driven below the warning line.

    Same hard constraints as `allocate`, but the desirability weights are
    progressively flattened (w**p, p: 0.5 -> 0.25 -> equal) until the resulting
    HHI is <= the warning threshold or weights are fully equal. This trades some
    short-term efficiency for diversification, exactly what Principle 2 asks for.
    """
    base = {c.campaign_id: scale_weight(c) for c in campaigns}
    spends: dict[str, int] = {}
    for power in (0.5, 0.25, 0.0):
        weights = {cid: (w ** power if w > 0 else 0.0) for cid, w in base.items()}
        spends, _ = _constrained_allocate(campaigns, weights, overrides, relax_platform_cap)
        if compute_hhi(spends) <= config.settings.hhi_warning_threshold:
            break
    return spends


def enforce_constraints(
    campaigns: list[Campaign],
    desired: dict[str, float],
    overrides: Optional[dict[str, str]] = None,
    relax_platform_cap: bool = False,
) -> dict[str, int]:
    """Correct an LLM-proposed allocation into a feasible, exact-budget one.

    The LLM's numbers are used only as *weights* (relative preference); the hard
    constraints and the exact-$85k normalization are enforced here regardless of
    what the model returned. This is Stretch Goal 1: never re-prompt for the sum,
    fix it mathematically. Human-in-the-loop `overrides` are applied on top.
    """
    # Treat explicit zeros as pauses; everything else keeps its relative size.
    weights = {c.campaign_id: max(0.0, float(desired.get(c.campaign_id, 0.0))) for c in campaigns}
    if not any(weights.values()):  # LLM gave us nothing usable -> baseline
        return allocate(campaigns, overrides, relax_platform_cap)
    spends, _ = _constrained_allocate(campaigns, weights, overrides, relax_platform_cap)
    return spends


def assert_valid(campaigns: list[Campaign], spends: dict[str, int]) -> None:
    """Hard invariants — raise loudly if any are violated (used in tests)."""
    assert sum(spends.values()) == config.settings.total_budget, "total != 85000"
    for c in campaigns:
        s = spends.get(c.campaign_id, 0)
        assert s == 0 or s >= c.min_viable_spend, f"{c.campaign_id} half-funded below min"
    totals = platform_totals(campaigns, spends)
    active_platforms = [p for p, t in totals.items() if t > 0]
    if len(active_platforms) > 1:
        for p, t in totals.items():
            assert t <= config.settings.platform_concentration_cap * config.settings.total_budget + 1, (
                f"platform {p} exceeds 55% cap"
            )
