"""Reasoning-graph caps, gating thresholds and tool budgets."""

from .base import ConfigGroup


class GraphSettings(ConfigGroup):
    # Total chunks kept per retrieval turn (table-locked hits plus vectors).
    max_section_chunks: int = 24

    # Small-to-big expansion (answer node widens each chunk to its section).
    section_expand_per_section: int = 4
    section_expand_max_chunks: int = 16

    # Retrieval relevance gate: drop vector chunks scoring below this cosine
    # (section-locked and "Table N" chunks bypass it).
    score_threshold: float = 0.2

    # Route: max rewritten sub-queries kept per turn.
    route_max_queries: int = 3

    # ``read_section`` tool: char budget for one section read. Above it the tool
    # returns the section intro plus child ids/sizes instead of raw text.
    section_read_max_chars: int = 12000
    section_list_tool_max_chars: int = 6000
    section_tool_max_chars: int = 16000
    section_intro_share: float = 0.35

    # ``read_page`` tool: char budget for one call, outer tool cap, and max pages/call.
    page_read_max_chars: int = 14000
    page_tool_max_chars: int = 16000
    page_read_max_pages: int = 10

    # Other builtin tool budgets & defaults.
    image_tool_max_chars: int = 6000
    keyword_tool_max_chars: int = 6000
    keyword_snippet_radius: int = 120
    default_tool_max_chars: int = 8000

    # Table hydration: inline rows injected into the answer context per table.
    table_max_rows: int = 40
    table_max_chars: int = 6000

    # Table tool: on-demand raw-table fetch before answer generation.

    # Bounded tool loop: max LLM -> tool rounds (0 disables provider-side tools).
    # Must allow short call chains, not just one call.
    tool_loop_max_rounds: int = 5
    # Tool results injected into the answer context per round, in chars.
    tool_result_max_chars: int = 6000
    # Cap on one document summary returned by ``get_document_insight``.
    insight_tool_max_chars: int = 4000
