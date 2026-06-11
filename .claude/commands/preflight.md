---
description: Full pre-submission check — tests, eval harness, CLI smoke, hygiene scan
---

Run the complete pre-submission verification for this repo and report a single
pass/fail summary at the end. Steps:

1. `uv run pytest -q` — all tests must pass.
2. `uv run python -m eval.harness` — must report 3/3 cases fully passed with
   100% on every metric and the budget hard-constraint OK. This regenerates
   `eval/logs/` (a required deliverable) — confirm the logs were rewritten.
3. `uv run python -c "from src.graph import build_graph; build_graph()"` — the
   LangGraph pipeline must compile.
4. CLI smoke test with auto-skipped questions:
   `uv run python -m src.main < /dev/null` — stdout must parse as JSON with
   `summary.total_allocated` exactly 85000 (works offline via the baseline).
5. Hygiene scan: no stale references to removed stacks
   (`grep -ri "pydantic_ai\|pydantic-ai\|pydantic_evals\|streamlit\|fastapi\|react\|to_web\|src.runner\|src.agents\|src.evals" src/ eval/ tests/ Makefile README.md CLAUDE.md`),
   `.env` contains no real secrets, and `.pytest_cache` is gitignored.

If anything fails, stop and fix it before continuing the checklist, then
re-run the failed step. Finish with a table: step → status.
