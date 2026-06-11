---
description: Prepare and verify the CLI demo (Jaeger traces + HITL run)
---

Prepare the CLI demo and verify it end-to-end:

1. Check prerequisites: Docker daemon running and the LLM endpoint reachable
   (`curl -s -m 5` the base URL from `.env` + `/models`).
2. `make otel-up` — start Jaeger; verify `curl -s localhost:16686/api/services`
   responds.
3. Smoke-test the HITL pipeline non-interactively:
   `printf '2\n1\n' | uv run python -m src.main > /tmp/plan.json` and confirm
   the plan totals exactly 85000 with a `fund_min` decision applied to
   tiktok_prospecting_golf.
4. Report readiness and the suggested live walkthrough:
   - `make run` — the conflict scan finds the brief's contradictions, grouped
     into 2-3 questions; answer one by number (option 2: fund despite CPA) and
     one in your own words; the plan prints with the operator-annotated
     rationale and `summary.human_decisions`.
   - `make eval` — 3/3 ground-truth cases (deterministic harness).
   - http://localhost:16686 — the trace tree for the run (both agent calls,
     latency, tokens).
