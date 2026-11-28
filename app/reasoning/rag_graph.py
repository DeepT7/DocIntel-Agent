"""LangGraph wiring: node registration, edges, and the ``run_rag`` entry point.

The nodes themselves live in the ``*_nodes`` modules. This module only owns the
graph topology and the public request wrapper.

The graph is a slim agentic RAG loop::

    classify -> (condense) -> retrieve -> answer

``classify`` sends ``chat`` straight to ``chat_node``; every other intent goes
through retrieval. There is no LLM grading step, no rewrite loop and no
external-search node: ``retrieve_node`` applies a deterministic score threshold,
and the answer LLM reaches the web only through the ``web_search`` tool inside
``answer_node``.
"""

from langgraph.graph import StateGraph, START, END

from app.core.models import RAGState
from app.core.text import clean_text
from app.core.tracing import (
    flush_traces,
    observe,
    set_trace_io,
    trace_context,
    update_current_span,
)
from app.reasoning import answer_nodes, conversation_nodes, retrieval_nodes
from app.reasoning.streaming import install_emitter, make_emitter, reset_emitter

# Register builtin agent tools (including ``web_search``) so ``get_openai_tools``
# in the answer loop can advertise them.
import app.tools  # noqa: F401,E402


builder = StateGraph(RAGState)
builder.add_node("classify", conversation_nodes.classify_node)
builder.add_node("chat", conversation_nodes.chat_node)
builder.add_node("condense", conversation_nodes.condense_node)
builder.add_node("retrieve", retrieval_nodes.retrieve_node)
builder.add_node("answer", answer_nodes.answer_node)

builder.add_edge(START, "classify")
# chat -> no retrieval; followup -> rewrite to standalone then retrieve;
# question -> already standalone, retrieve directly (no condense).
builder.add_conditional_edges(
    "classify",
    lambda state: state.get("intent", "question"),
    {"chat": "chat", "followup": "condense", "question": "retrieve"},
)
builder.add_edge("chat", END)
builder.add_edge("condense", "retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", END)

graph = builder.compile()


@observe("run_rag", capture_input=False, capture_output=False)
def run_rag(
    query: str,
    chat_history: list[dict] | None = None,
    scope: str | None = None,
    doc_paths: list[str] | None = None,
    top_k: int | None = None,
    allow_external: bool = True,
    thinking: bool = False,
    intent: str | None = None,
    queries: list[str] | None = None,
    emit=None,
) -> RAGState:
    """Run the graph once.

    ``emit`` (optional) receives ``(event, data)`` dicts for public progress
    events; nodes publish status lines through ``app.reasoning.streaming``.
    Without an emitter the turn behaves exactly as before.
    """
    query = clean_text(query)
    history = chat_history or []
    token = install_emitter(make_emitter(emit)) if emit is not None else None
    try:
        with trace_context(
            trace_name="run_rag",
            tags=["rag"],
            metadata={"query": query, "turns": len(history) // 2, "scope": scope, "doc_paths": doc_paths},
        ):
            result = graph.invoke(
                {
                    "query": query,
                    "chat_history": history,
                    "scope": scope,
                    "doc_paths": doc_paths,
                    "top_k": top_k,
                    "allow_external": allow_external,
                    "thinking": thinking,
                    "intent": intent,
                    "queries": queries or [],
                }
            )
    finally:
        if token is not None:
            reset_emitter(token)
    answer = result.get("answer", "")
    update_current_span(output=answer, query=query, num_sources=len(result.get("sources", [])))
    set_trace_io(input=query, output=answer)
    return result


# Backward-compatible re-exports: callers and older scripts import the nodes
# from this module. New code should import them from their ``*_nodes`` module.
classify_node = conversation_nodes.classify_node
chat_node = conversation_nodes.chat_node
condense_node = conversation_nodes.condense_node
retrieve_node = retrieval_nodes.retrieve_node
answer_node = answer_nodes.answer_node

__all__ = [
    "answer_node",
    "chat_node",
    "classify_node",
    "condense_node",
    "flush_traces",
    "graph",
    "retrieve_node",
    "run_rag",
]


if __name__ == "__main__":
    from app.reasoning.cli import run_cli

    run_cli()
