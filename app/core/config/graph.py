"""Reasoning-graph caps, gating thresholds and tool budgets."""

from .base import ConfigGroup


class GraphSettings(ConfigGroup):
    # Total chunks kept per retrieval turn (table-locked hits plus vectors).
    max_section_chunks: int = 24

    # Small-to-big expansion (answer node widens each chunk to its section).
    section_expand_per_section: int = 4
    section_expand_max_chunks: int = 16

    # Retrieval relevance gate: vector chunks scoring below this cosine are
    # dropped in ``retrieve_node``. Section-locked and "Table N" chunks bypass it.
    score_threshold: float = 0.2

    # Route: max rewritten sub-queries kept per turn.
    route_max_queries: int = 3

    # ``read_section`` tool: char budget for one section read. Above it the tool
    # returns the section intro plus its children (ids + sizes) instead of raw
    # text, so the model narrows down rather than receiving a truncated body.
    section_read_max_chars: int = 12000

    # Table hydration: inline rows injected into the answer context per table.
    table_max_rows: int = 40
    table_max_chars: int = 6000

    # Table tool: on-demand raw-table fetch before answer generation.
    table_tool_max_tables: int = 3
    table_tool_context_chars: int = 6000

    # Bounded tool-calling loop in answer_node: max rounds of LLM -> tool calls.
    # 0 disables provider-side tools (plain single-pass generation). Reading one
    # section can take list_sections -> read_section -> read_section(offset), so
    # the budget must allow a short chain, not just a single call.
    tool_loop_max_rounds: int = 5
    # Tool results injected into the answer context per round, in chars.
    tool_result_max_chars: int = 6000
    # Cap on one document summary returned by ``get_document_insight``.
    insight_tool_max_chars: int = 4000

    # Image tool: max figure stubs (id + caption) listed for the answer model.
    image_max_entries: int = 12
