"""Small, fast LLM utility calls used by the graph and the router.

These are single-prompt helpers (condense, classify). They all use the utility
model chain and keep thinking off so they stay cheap.
"""

import re

from app.core.config import (
    HISTORY_MAX_MESSAGES_CLASSIFY,
    MAX_TOKENS,
    OPENROUTER_UTILITY_MODELS,
)
from app.core.prompts import (
    build_condense_prompt,
    build_route_prompt,
)
from app.reasoning.formatting import format_history
from app.reasoning.generation import _generate


def condense_question(question: str, history: list[dict]) -> str:
    """Resolve a follow-up question into a standalone one using chat history.

    Skips the LLM call entirely when there is no history, so single-turn usage
    stays free of extra latency and API cost.
    """
    if not history:
        return question
    prompt = build_condense_prompt(question, format_history(history))
    try:
        rewritten = _generate(
            prompt, models=OPENROUTER_UTILITY_MODELS, max_tokens=MAX_TOKENS["condense"]
        ).strip().strip('"').strip()
    except Exception as error:
        print(f"condense_question failed, using original question: {error}")
        return question

    # Some models echo the follow-up before the rewrite; drop that prefix.
    if rewritten.lower().startswith(question.lower()):
        rewritten = rewritten[len(question):].lstrip(" :.-?")
    return rewritten.strip() or question


def classify_intent(query: str, history: list[dict] | None = None) -> str:
    """Route a message to "chat", "followup" or "question".

    - "chat": social/meta, no retrieval.
    - "followup": continues the conversation; retrieval should stay on the
      documents already in play.
    - "question": a new standalone question; retrieval should search everything.

    Language-agnostic: the utility model decides from the message itself, so no
    hard-coded word lists. Fails safe to "question" (search everything).
    """
    query = (query or "").strip()
    if not query:
        return "chat"
    prompt = build_route_prompt(query, format_history(history or [], max_messages=HISTORY_MAX_MESSAGES_CLASSIFY))
    try:
        raw = _generate(prompt, models=OPENROUTER_UTILITY_MODELS, max_tokens=MAX_TOKENS["classify_intent"]).lower()
    except Exception as error:
        print(f"classify_intent failed, defaulting to question: {error}")
        return "question"
    match = re.search(r"\b(chat|followup|question)\b", raw)
    return match.group(1) if match else "question"
