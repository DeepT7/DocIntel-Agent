"""Conversation nodes: intent routing, chit-chat, condense, fallback."""

from app.core.config import MAX_TOKENS
from app.core.models import RAGState
from app.core.prompts import build_chat_prompt
from app.core.tracing import observe, update_current_span
from app.reasoning.formatting import format_history
from app.reasoning.generation import _generate
from app.reasoning.utility import classify_intent, condense_question


@observe("classify_node", capture_output=False)
def classify_node(state: RAGState) -> dict:
    """Route the turn: chat / followup / question.

    If the caller already classified (the server needs the label to choose the
    document scope), reuse it instead of paying for a second model call.
    """
    intent = state.get("intent")
    if intent not in ("chat", "followup", "question"):
        intent = classify_intent(state["query"], state.get("chat_history"))
    update_current_span(intent=intent, query=state["query"])
    return {"intent": intent}


@observe("chat_node", capture_output=False)
def chat_node(state: RAGState) -> dict:
    """Reply to greetings/meta without touching the index."""
    query = state["query"]
    history = state.get("chat_history", []) or []
    prompt = build_chat_prompt(query, format_history(history))
    answer = _generate(prompt, max_tokens=MAX_TOKENS["chat_node"])
    update_current_span(output=answer, intent="chat")
    return {"context": "", "answer": answer, "sources": [], "intent": "chat"}


@observe("condense_node", capture_output=False)
def condense_node(state: RAGState) -> dict:
    """Rewrite a follow-up into a standalone query using chat history.

    Only a follow-up depends on earlier turns, so any other turn skips the extra
    model call: its own query is already self-contained. A ``standalone_query``
    already in the state (e.g. produced by an upstream router) is reused as-is.
    """
    query = state["query"]
    history = state.get("chat_history", []) or []
    standalone = str(state.get("standalone_query") or "")
    if not standalone:
        standalone = (
            condense_question(query, history)
            if state.get("intent") == "followup"
            else query
        )
    update_current_span(
        query=query,
        standalone_query=standalone,
        has_history=bool(history),
        rewritten=standalone != query,
    )
    return {"standalone_query": standalone}
