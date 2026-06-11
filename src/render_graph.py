"""Render the compiled LangGraph to docs/graph.mmd (+ docs/graph.png).

`make graph`. The .mmd is embedded in the README (GitHub renders mermaid
inline); the .png render goes through mermaid.ink and is skipped offline.
"""
from __future__ import annotations

from pathlib import Path

from .graph import build_graph

DOCS = Path(__file__).resolve().parents[1] / "docs"


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    g = build_graph().get_graph()
    (DOCS / "graph.mmd").write_text(g.draw_mermaid())
    print("wrote docs/graph.mmd")
    try:
        (DOCS / "graph.png").write_bytes(g.draw_mermaid_png())
        print("wrote docs/graph.png")
    except Exception as e:  # noqa: BLE001 — PNG render needs network (mermaid.ink)
        print(f"PNG render skipped: {' '.join(str(e).split())[:120]}")


if __name__ == "__main__":
    main()
