"""Write the graph's diagram, drawn from the code, to docs/graph_diagram.md.

Run from the project root after changing src/graph/ (free, no keys):
    python scripts/export_graph.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.graph.build import build_graph

OUTPUT = config.ROOT / "docs" / "graph_diagram.md"


def render() -> str:
    return (
        "# Graph diagram (generated)\n\n"
        "Made by `python scripts/export_graph.py` from `src/graph/build.py`; do not edit.\n"
        "Dotted arrows are choices. The paths are explained in [graph.md](graph.md).\n\n"
        f"```mermaid\n{build_graph().get_graph().draw_mermaid().strip()}\n```\n"
    )


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Written: {OUTPUT.relative_to(config.ROOT)}")
