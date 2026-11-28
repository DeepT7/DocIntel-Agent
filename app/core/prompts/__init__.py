"""Prompt store, split into groups.

    _render.py  placeholder filling
    answer.py   answer generation
    tools.py    tool-internal models (table fetch, image read)
    routing.py  intent / turn routers
    pipeline.py cards, insights, condensation, judging
    misc.py     small talk, no-context mode

``__init__`` re-exports everything, so ``from app.core.prompts import ...`` works
regardless of the module that defines it. Builders fill ``__PLACEHOLDER__`` tokens
in one regex pass (never ``str.format``, prompt bodies contain literal braces).
"""

from ._render import _block, _fill
from .answer import (
    _ANSWER_CORE,
    _ANSWER_USER,
    _EVIDENCE_CONTEXT_ONLY,
    _EVIDENCE_SHARED,
    _EVIDENCE_WITH_TOOLS,
    _TOOL_POLICY,
    build_answer_prompt,
    build_answer_system,
    build_answer_user,
)
from .misc import (
    CHAT_PROMPT,
    NO_CONTEXT_PROMPT,
    NO_CONTEXT_SYSTEM,
    build_chat_prompt,
    build_no_context_prompt,
)
from .pipeline import (
    CONDENSE_PROMPT,
    DOCUMENT_CARD_PROMPT,
    INSIGHT_MAP_PROMPT,
    INSIGHT_REDUCE_PROMPT,
    INSIGHT_SINGLE_PROMPT,
    JUDGE_PROMPT,
    build_condense_prompt,
    build_document_card_prompt,
    build_insight_map_prompt,
    build_insight_reduce_prompt,
    build_insight_single_prompt,
    build_judge_prompt,
)
from .routing import (
    ROUTE_PROMPT,
    TURN_ROUTER_PROMPT,
    build_route_prompt,
    build_turn_router_prompt,
)
from .tools import (
    IMAGE_INSPECT_PROMPT,
    TABLE_TOOL_PROMPT,
    build_image_inspect_prompt,
    build_table_tool_prompt,
)

__all__ = [
    "CHAT_PROMPT",
    "CONDENSE_PROMPT",
    "DOCUMENT_CARD_PROMPT",
    "IMAGE_INSPECT_PROMPT",
    "INSIGHT_MAP_PROMPT",
    "INSIGHT_REDUCE_PROMPT",
    "INSIGHT_SINGLE_PROMPT",
    "JUDGE_PROMPT",
    "NO_CONTEXT_PROMPT",
    "NO_CONTEXT_SYSTEM",
    "ROUTE_PROMPT",
    "TABLE_TOOL_PROMPT",
    "TURN_ROUTER_PROMPT",
    "build_answer_prompt",
    "build_answer_system",
    "build_answer_user",
    "build_chat_prompt",
    "build_condense_prompt",
    "build_document_card_prompt",
    "build_image_inspect_prompt",
    "build_insight_map_prompt",
    "build_insight_reduce_prompt",
    "build_insight_single_prompt",
    "build_judge_prompt",
    "build_no_context_prompt",
    "build_route_prompt",
    "build_table_tool_prompt",
    "build_turn_router_prompt",
]
