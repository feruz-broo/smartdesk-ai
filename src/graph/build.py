"""Connect the nodes into the graph (Step 8). The picture is in docs/graph_diagram.md."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src import config
from src.graph import nodes as n
from src.graph.state import State


def build_graph(
    deps: n.Deps | None = None, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    deps = deps or n.Deps()
    nodes = n.Nodes(deps)
    graph = StateGraph(State)
    for name in (
        "quick_reply",
        "summarize",
        "classify",
        "retrieve",
        "assess",
        "rewrite",
        "router",
        "generate",
        "validate",
        "service_status",
        "ticket_lookup",
        "ticket_draft",
        "approval",
        "create_ticket",
        "recover",
        "finish",
    ):
        graph.add_node(name, getattr(nodes, name))

    graph.add_edge(START, "quick_reply")
    graph.add_conditional_edges("quick_reply", n.after_quick_reply)
    graph.add_conditional_edges("summarize", n.error_or("classify"), ["classify", "recover"])
    graph.add_conditional_edges("classify", n.after_classify)
    # knowledge
    graph.add_conditional_edges("retrieve", n.error_or("assess"), ["assess", "recover"])
    graph.add_conditional_edges("assess", n.after_assess)
    graph.add_conditional_edges("rewrite", n.after_rewrite)
    graph.add_conditional_edges("router", n.error_or("generate"), ["generate", "recover"])
    graph.add_conditional_edges("generate", n.error_or("validate"), ["validate", "recover"])
    graph.add_edge("validate", "finish")
    # status and tickets
    for name in ("service_status", "ticket_lookup", "create_ticket"):
        graph.add_conditional_edges(name, n.error_or("finish"), ["finish", "recover"])
    graph.add_conditional_edges("ticket_draft", n.after_ticket_draft)
    graph.add_conditional_edges("approval", n.after_approval)
    # end
    graph.add_edge("recover", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


def open_checkpointer(path: Path | None = None) -> SqliteSaver:
    """Chats are saved after every node, so they survive an app restart."""
    connection = sqlite3.connect(
        path or config.CHECKPOINT_DB,
        check_same_thread=False,  # Streamlit uses several threads; SqliteSaver has a lock
        timeout=config.SQLITE_TIMEOUT_SECONDS,
    )
    return SqliteSaver(connection)
