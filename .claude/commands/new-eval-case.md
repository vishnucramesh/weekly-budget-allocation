---
description: Add a new ground-truth eval case and wire it through both harnesses
---

Add a new evaluation case to `historical_eval_cases.json`: $ARGUMENTS

1. Read `historical_eval_cases.json` to match the exact shape: `eval_case_id`,
   `description`, `total_budget`, `input_campaigns` (simplified schema — no
   cpa/conversion_volume/campaign_type required), and `ground_truth_output`
   keyed by campaign_id with `target_spend`, `action`, `expected_risk_flags`.
2. Design the scenario from the arguments (or propose one that covers a gap —
   current cases cover: min-viable fund-or-pause, opportunity cost/saturation,
   platform concentration; uncovered: multi-conflict briefs, infeasible floors,
   relaxed-cap decisions).
3. Derive the ground truth from the documented rules in `src/policy.py` and
   `src/config.py` — compute what the deterministic allocator SHOULD produce by
   hand first; do not run the allocator and paste its output back as truth
   (that makes the case tautological).
4. Append the case, then run `uv run pytest tests/test_policy.py -q` (it
   parametrizes over all cases automatically) and `uv run python -m eval.harness`.
5. If the system disagrees with your hand-derived truth, investigate which is
   wrong before tuning anything: a config threshold may legitimately need
   calibrating, but say so explicitly and re-run the FULL suite to prove the
   original three cases still pass.
6. Update the eval-results table in README.md with the new case row.
