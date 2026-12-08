"""Backward-compatible re-exports of the split reasoning helpers."""

from app.reasoning.answering import answer_question, generate_answer
from app.reasoning.formatting import format_context, format_history
from app.reasoning.generation import (
    _generate,
    _generate_with_tools,
    _generate_with_tools_openrouter,
)
from app.reasoning.utility import (
    classify_intent,
    condense_question,
)

__all__ = [
    "_generate",
    "_generate_with_tools",
    "_generate_with_tools_openrouter",
    "answer_question",
    "classify_intent",
    "condense_question",
    "format_context",
    "format_history",
    "generate_answer",
]
