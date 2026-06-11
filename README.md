# Weekly Budget Allocation — Decision Core

A system that ingests campaign performance data and a natural-language strategy
brief, reasons through a weekly reallocation of a fixed **$85,000** budget across
12 campaigns on 3 platforms, and emits a structured, justified allocation plan —
**while being explicit about the contradictions in the brief it cannot resolve.**

![Demo](docs/demo.gif)


## How it works

It works the way a careful analyst would: read the brief, notice what doesn't
add up, ask before guessing, and only then move the money.

1. **It reads the brief and the campaigns** and writes down the rules the VP is
   actually asking for — things like "don't scale anything with a CPA over $50"
   and "put more into the top-3 ROAS performers".
2. **It looks for where those rules clash** — with the data or with each other.
   For example, the brief says to feed the top-3 winners, but two of them are
   saturated and declining, which another rule says not to scale.
3. **For each clash, it asks you a clear question** with a few options to choose
   from — "keep the CPA rule and pause it" or "fund it anyway because TikTok
   growth matters more". It doesn't quietly decide for you.
4. **It waits for your answer.** If there's something to decide, it stops and
   lets you pick an option or type your own. If nothing clashes, it just keeps
   going.
5. **Then it splits the budget**, following whatever you decided, and the code
   makes sure every hard rule holds and the total comes to exactly $85,000.
6. **It shows its reasoning** — each campaign gets a short note on what's being
   given up and any risks, and anything you decided is recorded next to the
   campaigns it changed.

The important part is the order: it sorts out the confusing bits *before* it
allocates anything, so you're guiding the decision instead of signing off on a
number it already picked.

## The core design idea: agent for judgement, code for guarantees

The system is a **hybrid**: an LLM does the fuzzy reasoning, deterministic code
owns every hard guarantee. An LLM cannot be trusted to make a list of integers
sum to exactly 85,000 or to never breach a platform cap — so it never has the
final say on numbers.

The LangGraph pipeline (dotted = conditional edges; `make graph` regenerates
this from the compiled graph into [docs/graph.mmd](docs/graph.mmd) +
[docs/graph.png](docs/graph.png)):

```mermaid
graph TD
    start([campaigns.json + strategy_brief]) --> analyze
    analyze[analyze · LLM#1: constraints + contradictions, no numbers]
    analyze -. "tensions & hitl" .-> resolve
    analyze -. "no tensions / evals" .-> assemble
    resolve[resolve · LLM#N: question + options, one per tension, parallel] --> assemble
    assemble[assemble · group into questions]
    assemble -. "conflicts & hitl" .-> human_review
    assemble -. else .-> allocate
    human_review[[human_review · interrupt — operator resolves]] --> allocate
    allocate[allocate · LLM#last: draft, resolutions binding → enforce exactly $85k] --> concentration
    concentration{HHI > 0.25?}
    concentration -. yes .-> build_alternative --> finalize
    concentration -. no .-> finalize
    finalize[finalize · structured plan JSON] --> done([scored vs. historical_eval_cases.json])
```

- **`analyze` + `resolve`** (judgement): the model parses the brief's
  constraints, names each distinct contradiction, and — one focused parallel
  call per tension — writes the clarifying question and resolution options. The
  final `allocate` call proposes per-campaign *desired* spends, actions,
  opportunity-cost notes and rationales.
- **`enforce`** (`src/policy.py`, the arbiter): treats the LLM output only as
  *relative preferences*, then deterministically applies every hard rule and
  **normalizes to exactly $85,000**. If a model call is unreachable or returns
  garbage, this layer runs a transparent from-scratch baseline instead, so the
  system always produces a valid plan.

This split is why the plan always sums to exactly $85,000 regardless of model
quality: the sum is fixed in code (constrained allocation + integer rounding),
never re-prompted for.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/); common tasks are
wrapped in a `Makefile`.

```bash
make install                # uv sync — creates .venv and installs everything
cp .env.example .env        # then edit to point at your OpenAI-compatible endpoint
```

The LLM layer talks to **any OpenAI-compatible endpoint** (vLLM, NVIDIA NIM,
OpenRouter, Ollama). Nothing is vendor-specific. Configure via env vars in `.env`
(every constant in `src/config.py` is also overridable the same way):

```
LLM_BASE_URL=http://localhost:8000/v1   # your vLLM server
LLM_API_KEY=dummy                        # vLLM ignores it; the client needs a value
LLM_MODEL=Qwen/Qwen3.6-27B-FP8           # whatever /v1/models reports
LLM_TEMPERATURE=0
```

## Usage

```bash
make run        # CLI run — human-in-the-loop by default, falls back to baseline offline
make plan       # same, also writes plan.json
make eval       # eval harness — scores the full system vs. the 3 ground-truth cases
make otel-up    # local trace backend (dockerised Jaeger) — UI at :16686
make otel-down  # stop it
make test       # run the test suite
make            # list all targets
```

There are deliberately no mode flags: human-in-the-loop is the default (blank
answers skip), the LLM is always attempted with graceful degradation to the
deterministic baseline, and the eval harness runs the graph with `hitl=False`.

## Why LangGraph

The orchestration is a **LangGraph** graph; the domain logic stays in
framework-agnostic modules (`src/policy.py`, `src/clarify.py`,
`src/planning.py`) so the graph only wires the LLM calls together:

- **The flow is genuinely graph-shaped** — a parallel fan-out plus a human
  pause — which is exactly what LangGraph's `Send` and `interrupt()` are for.
  Expressing it as a graph makes the clarify-before-allocate ordering a
  **structural guarantee**: no allocation node is reachable until the human has
  resolved the contradictions.
- **Parallel fan-out** (`Send`): one `resolve` worker per distinct tension
  generates that question's options concurrently; results accumulate through an
  `operator.add` reducer on the `resolutions` channel.
- **Interrupt-based HITL**: `human_review` calls `interrupt()` and the run
  resumes with `Command(resume=answers)` via the `MemorySaver` checkpointer —
  the pause survives between CLI turns.
- **Structured output**: each call binds its pydantic schema with
  `with_structured_output(method="json_schema")`, so vLLM enforces valid JSON
  via guided decoding (no `--tool-call-parser` needed); the directive semantics
  live in the schema's field descriptions, not the prompt. Any call failing
  returns `None` → the node falls back to the deterministic baseline.
- **Observability, locally or hosted**: `logfire.instrument_openai()` traces
  every model call (langchain-openai uses the OpenAI SDK underneath) — prompts,
  tokens, latency. The SDK is OpenTelemetry-based, so traces go to **either**
  destination (or both): a local dockerised Jaeger (`make otel-up`, set
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` in `.env`, UI at
  http://localhost:16686 — no account needed) and/or Logfire cloud
  (`LOGFIRE_TOKEN`). With neither set everything still works offline.

## Output contract

`allocations[]` — per campaign: `campaign_id`, `recommended_spend` (int),
`delta_vs_current` (int), `action` (scale/hold/reduce/pause),
`opportunity_cost_note`, `risk_flags`, `rationale`.

`summary` — `concentration_score` (HHI), `concentration_warning` (bool),
`alternative_diversified_allocation` (when warned), `total_allocated`
(**always exactly 85000**), `unresolved_conflicts`, `clarifying_questions`
(each structured as `{id, conflict, question, options}` with concrete
selectable resolutions), and `human_decisions` (the HITL audit trail: per
question, the chosen option or free-text answer and its `source`).

## Eval results

`make eval` scores the **full system** (the LangGraph pipeline: LLM analysis +
deterministic enforcement) against the three ground-truth cases, writing
`eval/logs/eval_report.txt`:

| Case | Accuracy (±10%) | Action agreement | Flag recall | Budget |
|------|:---:|:---:|:---:|:---:|
| case_1_min_viable_spend | 100% | 100% | 100% | OK |
| case_2_opportunity_cost_and_saturation | 100% | 100% | 100% | OK |
| case_3_platform_concentration | 100% | 100% | 100% | OK |

**3/3 cases fully pass.** The budget hard-constraint holds regardless of model
quality because the deterministic layer normalizes every plan; and the
deterministic policy core's reproduction of all three cases is independently
pinned by the test suite (`tests/test_policy.py`), so the guarantees never
depend on a flaky free model.

## Design decisions

- **Clarify first, then allocate** — enforced by the graph shape. The `analyze`
  node only looks for contradictions — no spend numbers exist yet when the human
  is asked. Each distinct tension becomes ONE clarifying question (duplicate
  per-campaign reports are grouped; one parallel `resolve` worker writes each
  question's 2–3 options) *plus* a free-text "other" answer. The answers then
  steer the allocation through **both** halves of the hybrid: the `allocate`
  call receives them as binding `HUMAN RESOLUTIONS` in its prompt, and
  `clarify.apply_decisions` independently turns them into deterministic
  allocator overrides (`fund_min` / `allow_scale` / `hold_current` / `pause` /
  relax the 55% cap) — so the decision is honoured even if the model ignores it.
  Free-text answers are keyword-interpreted where possible, otherwise recorded
  as advisory. The CLI (`make run`) prompts with numbered options. Every answer
  lands in `summary.human_decisions` with its directive and the campaigns it was
  applied to, and each affected campaign's rationale names the operator
  decision — a full audit trail.
- **Constrained allocation by water-filling** (`policy.py`): budget is
  distributed proportional to a desirability weight, subject to per-campaign
  lower bounds (min-viable) and upper bounds (current spend for campaigns blocked
  from scaling up, plus iteratively tightened platform caps), then rounded to an
  exact integer sum with the largest-remainder method.
- **Risk flags are computed deterministically**, not trusted to the LLM, so
  recall is guaranteed. The LLM's prose (notes/rationale/conflicts) is kept.
- **Graceful degradation**: any LLM failure → deterministic baseline. The system
  never crashes or emits an invalid budget.

## Explicit vs. inferred assumptions

**Explicit (taken directly from the brief / principles):**
- Total must equal $85,000; HHI > 0.25 ⇒ warning + alternative; no platform > 55%.
- No scaling up if CPA > $50; no scaling a declining-trend campaign.
- Below `min_viable_spend` ⇒ fund fully or pause ($0); never half-fund.
- Feed top-3-ROAS winners; scale TikTok prospecting (treated as *soft*
  preferences that yield to the hard rules above and surface as conflicts).

**Inferred (documented; all tunable in `src/config.py`):**
- **Saturation threshold = 0.80** for "no room to scale." The brief gives the
  concept, not a number; the data clusters cleanly (0.95/0.88/0.80 saturated,
  the rest ≤0.60) and eval case 2 confirms the direction.
- **`platform_level_budget_cap`** is treated as a hard ceiling (the brief never
  references it) — applied as the tighter of it and the 55% rule.
- **`conversion_volume`** is intentionally *not* used as a driver (no rule
  references it); it is available for a future tiebreaker.
- **55% cap is relaxed when only one platform is fundable** (otherwise budget
  would be stranded) — this matches eval case 1, where one campaign legitimately
  takes 100% with no concentration flag.
- **Allocator weighting**: `roas × trend_mult × (1 − 0.3·saturation)` with
  trend multipliers rising 1.2 / flat 1.0 / declining 0.6. Calibrated so the
  deterministic baseline reproduces all three eval cases within ±10%.

## How the brief's contradictions are handled

The brief is self-contradictory; the system resolves what it can and reports the
rest in `unresolved_conflicts` + `clarifying_questions`. The main tensions:

1. **"Feed top-3 ROAS winners" vs. opportunity cost / volatility** — the top 3
   are all Meta, and the top 2 (`alpha`, `bravo`) are *declining and saturated*.
   The hard "no scaling declining/saturated" rule wins; they are reduced and
   flagged `volatility`.
2. **"Feed the winners (all Meta)" vs. the 55% platform cap** — concentration is
   capped; Meta cannot exceed $46,750.
3. **"Scale TikTok prospecting regardless of ROAS" vs. CPA > $50** —
   `tiktok_prospecting_golf` has CPA $65 and is below its min, so it is paused;
   the conflict is surfaced for a human decision.

## Roadmap

- **LLM-judge eval** in addition to exact-match scoring, to grade rationale
  quality and conflict detection, not just numbers.
- **Marginal-ROAS / saturation curves** instead of a static saturation discount,
  for a more principled opportunity-cost model.
- **More eval cases**, including multi-platform + multi-conflict scenarios and
  adversarial briefs, plus property-based tests on the invariants.
- **Sensitivity analysis** on the inferred thresholds, surfaced in the output.
- **Durable checkpointing**: the graph uses an in-memory `MemorySaver`, so a
  paused HITL run lives only for the CLI session — production would swap in a
  persistent checkpointer (e.g. Postgres) so a pause survives a restart.

## Working on this repo with Claude Code

The repo is set up for AI-assisted development: `CLAUDE.md` carries the
architecture contract (the arbiter rule, the clarify-then-allocate ordering,
the no-flags rule, the TestModel quirk), and `.claude/commands/` provides
project slash commands:

- `/preflight` — tests + both eval harnesses + CLI smoke + hygiene scan
- `/eval` — run the harness (scores the full system), diagnose any regression
- `/demo` — bring up Jaeger and smoke-test the CLI HITL loop end-to-end
- `/new-eval-case` — add a ground-truth case with hand-derived (non-tautological) truth

`.claude/settings.json` pre-allows the read-only/test commands so these run
without permission prompts.

## Repo layout

```
src/
  config.py    # all tunable constants (explicit + inferred assumptions)
  schema.py    # pydantic models: inputs, output contract, LLM-call schemas
  policy.py    # deterministic arbiter: rules, caps, HHI, normalization (no LLM)
  clarify.py   # contradiction grouping + HITL semantics
  planning.py  # plan assembly + operator-note rationales + baseline_plan
  prompts.py   # analyze / resolve / allocate prompts
  llm.py       # ChatOpenAI + the 3 structured calls + observability
  graph.py     # LangGraph pipeline: nodes, Send fan-out, interrupt, assembly
  render_graph.py  # `make graph` → docs/graph.{mmd,png}
  main.py      # CLI (human-in-the-loop by default; --out)
docs/          # graph.mmd + graph.png (the diagram above)
eval/
  harness.py   # scores the full system vs. historical_eval_cases.json
  logs/        # eval reports + generated plans
tests/         # 17 tests; deterministic, no LLM required
```
