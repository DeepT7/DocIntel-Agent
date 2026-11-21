"""Compatibility facade for the reasoning helpers.

The implementation was split by responsibility:

* ``app.reasoning.generation``   — provider calls (plain + tool rounds)
* ``app.reasoning.formatting``   — context/history rendering
* ``app.reasoning.utility``      — condense/classify calls
* ``app.reasoning.section_router`` — self-query section resolution
* ``app.reasoning.answering``    — single-shot generate/answer helpers

Existing imports keep working through these re-exports; new code should import
from the module that owns the behavior.
"""

from app.reasoning.answering import answer_question, generate_answer
from app.reasoning.formatting import format_context, format_history
from app.reasoning.generation import (
    _generate,
    _generate_with_tools,
    _generate_with_tools_openrouter,
)
from app.reasoning.section_router import resolve_section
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
    "resolve_section",
]
