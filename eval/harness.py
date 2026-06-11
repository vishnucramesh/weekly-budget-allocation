"""Evaluation harness.

Runs the system against each scenario in historical_eval_cases.json and
scores it on the four required metrics:

  * allocation accuracy  : recommended_spend within +/-10% of ground truth
  * action agreement     : scale/hold/reduce/pause matches
  * risk-flag recall     : every ground-truth flag was caught
  * budget constraint    : HARD FAIL if total != the case budget

Scores the real system end to end: the full LangGraph pipeline (LLM analysis +
deterministic enforcement), run with the clarifying questions auto-skipped
(`hitl=False`) since evals have no human. If the LLM endpoint is unreachable,
each node degrades to the deterministic baseline, so the harness always
produces logs. Writes a report under eval/logs/ and prints a summary table.

Usage:
    python -m eval.harness
"""
from __future__ import annotations

import json
from pathlib import Path

from src.graph import build_graph

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "historical_eval_cases.json").read_text())
TOL = 0.10
EVAL_BRIEF = ("Allocate the budget to maximise risk-adjusted return, honouring "
              "opportunity cost, the 55% platform cap, and min-viable-spend.")


def _within_tol(got: int, truth: int) -> bool:
    if truth == 0:
        return got == 0
    return abs(got - truth) <= TOL * truth


def run_case(case: dict) -> dict:
    graph = build_graph()
    cfg = {"configurable": {"thread_id": f"eval-{case['eval_case_id']}"}}
    plan = graph.invoke({
        "campaigns_raw": case["input_campaigns"],
        "brief": EVAL_BRIEF,
        "total_budget": case["total_budget"],
        "hitl": False,  # no human in evals; the graph runs straight through
    }, cfg)["plan"]

    by_id = {a["campaign_id"]: a for a in plan["allocations"]}
    total = plan["summary"]["total_allocated"]
    budget_ok = total == case["total_budget"]

    rows, acc_hits, act_hits, recall_hits, n = [], 0, 0, 0, 0
    for cid, gt in case["ground_truth_output"].items():
        got = by_id[cid]
        n += 1
        acc = _within_tol(got["recommended_spend"], gt["target_spend"])
        act = got["action"] == gt["action"]
        caught = set(gt["expected_risk_flags"]).issubset(set(got["risk_flags"]))
        acc_hits += acc
        act_hits += act
        recall_hits += caught
        rows.append({
            "campaign_id": cid,
            "spend_got": got["recommended_spend"], "spend_truth": gt["target_spend"], "accuracy": acc,
            "action_got": got["action"], "action_truth": gt["action"], "action_ok": act,
            "flags_got": got["risk_flags"], "flags_truth": gt["expected_risk_flags"], "recall_ok": caught,
        })

    return {
        "eval_case_id": case["eval_case_id"],
        "budget_ok": budget_ok, "total": total, "budget_expected": case["total_budget"],
        "allocation_accuracy": acc_hits / n,
        "action_agreement": act_hits / n,
        "risk_flag_recall": recall_hits / n,
        "passed": budget_ok and acc_hits == n and act_hits == n and recall_hits == n,
        "rows": rows,
    }


def format_report(results: list[dict]) -> str:
    lines = ["=" * 78, "EVAL HARNESS REPORT", "=" * 78]
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        lines.append(f"\n[{status}] {r['eval_case_id']}")
        lines.append(f"  budget: ${r['total']} / ${r['budget_expected']} "
                     f"({'OK' if r['budget_ok'] else 'HARD FAIL'})")
        lines.append(f"  allocation_accuracy={r['allocation_accuracy']:.0%}  "
                     f"action_agreement={r['action_agreement']:.0%}  "
                     f"risk_flag_recall={r['risk_flag_recall']:.0%}")
        for row in r["rows"]:
            a = "ok" if row["accuracy"] else "MISS"
            ac = "ok" if row["action_ok"] else "MISS"
            rc = "ok" if row["recall_ok"] else "MISS"
            lines.append(
                f"    - {row['campaign_id']:26} "
                f"spend {row['spend_got']:>6}/{row['spend_truth']:<6}[{a:4}] "
                f"action {row['action_got']:>6}/{row['action_truth']:<6}[{ac:4}] "
                f"flags {row['flags_got']}/{row['flags_truth']}[{rc}]"
            )
    n_pass = sum(r["passed"] for r in results)
    lines += ["", "-" * 78, f"SUMMARY: {n_pass}/{len(results)} cases fully passed",
              f"  mean allocation_accuracy = {sum(r['allocation_accuracy'] for r in results)/len(results):.0%}",
              f"  mean action_agreement    = {sum(r['action_agreement'] for r in results)/len(results):.0%}",
              f"  mean risk_flag_recall    = {sum(r['risk_flag_recall'] for r in results)/len(results):.0%}",
              f"  budget hard-constraint   = {sum(r['budget_ok'] for r in results)}/{len(results)} OK",
              "=" * 78]
    return "\n".join(lines)


def main() -> None:
    results = [run_case(c) for c in CASES]
    report = format_report(results)
    print(report)

    logdir = ROOT / "eval" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "eval_report.txt").write_text(report)
    (logdir / "eval_results.json").write_text(json.dumps(results, indent=2))
    print("\nlogs written to eval/logs/eval_report.txt")


if __name__ == "__main__":
    main()
