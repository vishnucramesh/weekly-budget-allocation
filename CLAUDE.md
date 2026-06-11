# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The decision core of a weekly paid-media budget allocator: ingest 12 campaigns
+ a self-contradictory VP brief, reason through a reallocation of exactly
**$85,000**, and emit a structured plan that is explicit about the brief's
contradictions. A LangGraph pipeline does judgement; deterministic code owns
every hard guarantee.

## Commands

```bash
make install            # uv sync
make test               # full suite (uv run pytest -q) — deterministic, no LLM needed
uv run pytest tests/test_policy.py -q             # one file
uv run pytest tests/test_graph.py::test_pause_then_resume_applies_decision -q   # one test

make run | plan         # CLI (python -m src.main [--out]) — HITL by default
make eval               # required harness: scores the full system (graph, hitl=False); writes eval/logs/
make otel-up|otel-down  # dockerised Jaeger trace backend (UI :16686)
```

There are deliberately **no mode flags** (no `--no-llm`, no `--hitl`): HITL is
on whenever the graph is invoked with `hitl=True` (the CLI default; blank
answers skip), and every LLM node degrades to the deterministic baseline.
The eval harness sets `hitl=False` so the graph runs straight through.

**Port 8000 is the local LLM server** (`LLM_BASE_URL` in `.env`, vLLM serving
Qwen) — don't bind anything there.

## Architecture

### The one rule that governs everything

`src/policy.py` (the arbiter) is the only place allocations are computed, and it
never calls an LLM. LLM output is treated as *relative preferences* only;
`enforce_constraints()` re-derives a feasible integer allocation that always
sums to exactly $85,000 (water-fill + largest-remainder rounding), respects
fund-fully-or-pause minimums, scale-up gates (CPA > $50, declining trend,
saturation ≥ 0.80) and the 55% platform cap. `assert_valid()` states the
invariants. Any change that could make `make eval` drop below 3/3 at 100% is
wrong — the eval cases are the contract.

### The graph (ordering is load-bearing)

`src/graph.py` is orchestration only:

```
analyze ─(Send fan-out, 1 per tension)─► resolve ─► assemble
assemble ─(conflicts & hitl)─► human_review[interrupt] ─► allocate
         └────────────────(else)──────────────────────► allocate
allocate ─► concentration ─(HHI>0.25)─► build_alternative ─► finalize
```

1. `analyze` (LLM #1, `llm.analyze`) — constraints + contradiction *stubs*; no
   spend numbers exist yet. `clarify.group_contradictions` dedupes the stubs by
   tension category (`cpa`/`winners`/`concentration`/`general`) into `groups`.
2. `fan_out` returns `[Send("resolve", …)]` — one **parallel** worker per
   distinct tension. Each `resolve` (LLM #N) writes that tension's question +
   options (each option carries a machine directive: `fund_min`, `allow_scale`,
   `hold_current`, `pause`, `relax_platform_cap`, `none`) and appends a
   `{group, set}` pair to the `resolutions` channel (needs the `operator.add`
   reducer — see fundamentals skill).
3. `assemble` (`clarify.assemble_questions`) pairs groups with their resolution
   sets; model options used when sane, else category templates.
4. `human_review` (`interrupt`) — only when `questions and hitl`. Answers →
   `clarify.apply_decisions` → overrides. Answered groups leave
   `unresolved_conflicts`; re-raised variants are dropped by
   `clarify.filter_new_conflicts` in `allocate`.
5. `allocate` (LLM #last) — answers go in as binding `HUMAN RESOLUTIONS`, AND
   `policy.enforce_constraints` applies the overrides deterministically, so a
   decision holds even if the model ignores it.

The graph SHAPE guarantees clarify-before-allocate: no allocation node is
reachable until `assemble`/`human_review`. Do not add an edge that bypasses it.

### Framework-agnostic core (carried across the Pydantic-AI→LangGraph swap)

`policy.py` (arbiter), `clarify.py` (grouping + HITL semantics), `planning.py`
(`build_plan` + `baseline_plan` + "Operator decision applied" notes),
`schema.py`, `prompts.py`, `config.py` know nothing about LangGraph. `src/llm.py`
is the only model-touching module: `make_llm()` + three calls
(`analyze`/`resolve_one`/`draft_allocation`), each
`with_structured_output(method="json_schema")` so bare vLLM enforces it via
guided decoding (the tool-calling default 400s without `--tool-call-parser`).
Each returns `None` on failure → the node falls back to `policy.allocate` /
`planning.baseline_plan`. Never re-implement HITL or allocation logic outside
clarify/policy/planning.

## Testing notes

- Everything runs without an endpoint; the three `src.llm` functions are
  monkeypatched (`src.graph.llm.analyze` etc.) to return canned schema objects.
- State stores plain dicts only (the fan-out stores `set.model_dump()`, not the
  pydantic object) so the checkpointer serializes cleanly — keep it that way.
- `tests/test_policy.py` parametrizes over the three historical eval cases;
  treat those assertions as immovable.
- CLI stdout must stay pure plan JSON — prompts/logs go to stderr
  (`input()` prompts are printed to stderr explicitly).

## Config & observability

All configuration goes through `src/config.py:Settings` (pydantic-settings,
env/.env) — never `os.getenv`/dotenv directly. The README's "explicit vs
inferred" section maps 1:1 to this file. Observability:
`otel_exporter_otlp_endpoint` (local Jaeger via `make otel-up`) and/or
`logfire_token`. The one exception in `setup_observability()`: the endpoint is
mirrored into `os.environ` because the OTel exporter SDK only reads the
process env; metrics export is disabled when only Jaeger is configured (it
accepts traces only — metrics export would log 404s).
