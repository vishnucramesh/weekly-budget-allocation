---
description: Run the eval harness (scores the full system) and summarize results
---

Run the evaluation and summarize results:

1. Verify the LLM endpoint is reachable (`curl -s -m 5 $LLM_BASE_URL/models`,
   base URL from `.env`). If it is down, note that the harness will fall back to
   the deterministic baseline inside the graph (it still produces logs).
2. Run the harness: `uv run python -m eval.harness`. It runs the full LangGraph
   pipeline per case (`hitl=False`) and writes `eval/logs/eval_report.txt` +
   `eval_results.json`.
3. Check the result: 3/3 cases, all metrics 100%, budget OK. If a case
   regressed, show its per-campaign rows from `eval/logs/eval_results.json` and
   diagnose whether it's the LLM's draft or a policy rule/threshold in
   `src/config.py` — do NOT change `historical_eval_cases.json` to make a
   failure pass. (The deterministic core's reproduction of all 3 cases is
   separately guaranteed by `tests/test_policy.py`.)

Report a compact summary: per-case metrics, mean scores, and any
fallback-to-baseline events from the logs.
