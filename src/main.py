"""CLI: run the allocator on campaigns.json + strategy_brief.txt.

    python -m src.main                  # human-in-the-loop is the default
    python -m src.main --out plan.json  # also write the plan to a file

When the brief has contradictions, each distinct tension becomes one question:
pick an option by number, type a free-text answer, or leave blank to skip — the
decision steers both the model's reasoning and the deterministic allocator. If
the LLM endpoint is unreachable, the deterministic baseline produces the plan;
either way the total is exactly on budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langgraph.types import Command

from .graph import build_graph
from .llm import setup_observability

ROOT = Path(__file__).resolve().parents[1]


def load_inputs() -> dict:
    data = json.loads((ROOT / "campaigns.json").read_text())
    brief = (ROOT / "strategy_brief.txt").read_text()
    return {"campaigns_raw": data["campaigns"], "brief": brief,
            "total_budget": data["total_weekly_budget"], "hitl": True}


def ask_human(questions: list[dict]) -> list[dict]:
    """Prompt the operator per question: pick an option by number, type a
    free-text answer, or leave blank to skip. Prompts go to stderr so stdout
    stays pure plan JSON."""
    print("\n=== HUMAN-IN-THE-LOOP: unresolved conflicts ===", file=sys.stderr)
    answers = []
    for q in questions:
        options = q.get("options", [])
        print(f"\nQ: {q['question']}", file=sys.stderr)
        if q.get("affected_campaigns"):
            print(f"   (affects: {', '.join(q['affected_campaigns'])})", file=sys.stderr)
        for j, opt in enumerate(options, 1):
            print(f"  {j}. {opt}", file=sys.stderr)
        prompt = (f"Pick 1-{len(options)}, type your own answer, or leave blank to skip: "
                  if options else "Your answer (blank to skip): ")
        print(prompt, file=sys.stderr, end="", flush=True)
        try:
            raw = input().strip()
        except EOFError:
            raw = ""
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            answers.append({"question_id": q["id"], "answer": options[int(raw) - 1], "source": "option"})
        elif raw:
            answers.append({"question_id": q["id"], "answer": raw, "source": "custom"})
        else:
            answers.append({"question_id": q["id"], "answer": "", "source": "skipped"})
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(description="Weekly budget allocator")
    ap.add_argument("--out", type=str, default=None, help="write plan JSON to this path")
    args = ap.parse_args()

    tracing = setup_observability()
    if tracing:
        print(f"  ▸ tracing: {tracing}", file=sys.stderr)

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "main-run"}}
    result = graph.invoke(load_inputs(), cfg)
    while "__interrupt__" in result:
        answers = ask_human(result["__interrupt__"][0].value["clarifying_questions"])
        result = graph.invoke(Command(resume=answers), cfg)
    plan = result["plan"]

    text = json.dumps(plan, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
