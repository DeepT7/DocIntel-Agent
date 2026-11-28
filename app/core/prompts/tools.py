"""Prompts sent to tool-internal models (not to the answer model).

These never appear in the answer turn's context: they go to a small auxiliary
model the tool itself runs — the utility model that picks raw tables to fetch, and
the vision model that reads one figure for ``inspect_image``.
"""

from ._render import _fill

# --------------------------------------------------------------------------- #
# Table tool: fetch full raw tables before answering
# --------------------------------------------------------------------------- #
TABLE_TOOL_PROMPT = """You decide whether the answer needs full raw table rows.

The context below may contain table stubs (columns and row entities only) or
tables truncated for length. You may request the complete raw table by id.

Available tables (id | table number | caption | columns | rows | file):
__TABLES__

Current context:
__CONTEXT__

User question:
__QUERY__

Rules:
- Request a table ONLY when its exact rows/cells are needed to answer and the
  context does not already contain them.
- Prefer the smallest set of tables that can answer the question.
- Use only ids listed above. Never invent an id.
- Return at most __MAX_TABLES__ ids.

Return ONLY JSON, no prose:
{"table_ids": ["<id>", ...]}
Use {"table_ids": []} when no fetch is needed.

JSON:"""


def build_table_tool_prompt(
    query: str, context: str, tables: str, max_tables: int
) -> str:
    return _fill(
        TABLE_TOOL_PROMPT,
        query=query,
        context=context or "(none)",
        tables=tables or "(none)",
        max_tables=str(max_tables),
    )


# --------------------------------------------------------------------------- #
# Image read (vision model via the ``inspect_image`` agent tool)
# --------------------------------------------------------------------------- #
# The VLM is the "eyes": output is a factual tool result, not user prose.
IMAGE_INSPECT_PROMPT = """You read a figure extracted from a document and describe what it actually shows, so a text-only assistant can answer questions about it.

Figure metadata and focus:
__CONTEXT__

Rules:
- Report only what is visibly in the image: titles, axis labels, legends, category names, numbers, arrows, boxes, and the relationships between them.
- If it is a chart, give the series/categories and their key values or trends, quoting numbers exactly as shown.
- If it is a diagram or architecture figure, describe the components and how they connect, in reading order.
- If it is a screenshot or table image, transcribe the meaningful text and structure.
- If the focus names a specific detail, answer that detail first, then add brief supporting observations.
- Do not guess values that are not legible; say "not legible" instead.
- Do not add outside knowledge or interpretations the image does not support.
- Keep it under __MAX_WORDS__ words. Plain text, no preamble.

Description:"""


def build_image_inspect_prompt(context: str, max_words: int = 250) -> str:
    return _fill(
        IMAGE_INSPECT_PROMPT,
        context=context or "(none)",
        max_words=str(max_words),
    )
