"""Whole-document summary tool: ``get_document_insight``.

Vector retrieval returns only the chunks that match the question, which is the
wrong shape for "summarize this file" / "what is this document about": the
answer needs the whole document, not the best-matching fragments.

The summary itself is the existing Insight capability
(``app.capabilities.insights``): a cached, map-reduced overview per document.
This module only wraps it as an agent tool, so the split stays the same as
``read_raw_table``:

* the capability owns the work (read chunks, map-reduce, cache by content hash);
* the tool owns the LLM contract (argument schema, description, bounded output).

The tool deliberately exposes none of the pipeline's internals (cache paths,
hash keys, chunk ids): the model names a document from
``<available_documents>`` and gets Markdown back.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.capabilities.insights import get_insight, summarize_source
from app.core.config import INSIGHT_TOOL_MAX_CHARS
from app.core.scope import normalize_root
from app.tools.base import ToolContext
from app.tools.registry import register_tool


class GetDocumentInsightArgs(BaseModel):
    """Arguments for ``get_document_insight``.

    ``path`` is the relative path exactly as listed in ``<available_documents>``
    (for example ``papers/foo.pdf``), not a bare file name and not an absolute
    path: chunk lookups are keyed by ``(scope root, relative path)``.

    ``refresh`` forces a rebuild when the cached summary is believed current —
    useful after the user says a document changed without a re-index.
    """

    path: str = Field(
        ...,
        description=(
            "Relative path of the document exactly as listed under "
            "<available_documents>, e.g. 'papers/foo.pdf'."
        ),
    )
    refresh: bool = Field(
        default=False,
        description="Rebuild the summary even when a current cached one exists.",
    )


def _document_insight(rel_path: str, ctx: ToolContext, *, refresh: bool = False) -> dict:
    """Cached summary when fresh, otherwise build one — the tool's core logic.

    Separated from the handler so it can be tested and reused without going
    through the registry.
    """
    scope = ctx.scope_dir
    if not scope:
        return {"error": "No document scope is open for this turn."}

    rel_path = (rel_path or "").strip().lstrip("/").replace("\\", "/")
    if not rel_path:
        return {"error": "A document path is required."}

    root = normalize_root(scope)
    cached = get_insight(root, rel_path)
    if cached is not None and not refresh and not cached.get("stale"):
        return {
            "path": rel_path,
            "summary": cached.get("summary") or "",
            "chunks": cached.get("chunks", 0),
            "cached": True,
        }

    built = summarize_source(root, rel_path, force=refresh)
    if built.get("error"):
        return {"error": built["error"], "path": rel_path}
    return {
        "path": rel_path,
        "summary": built.get("summary") or "",
        "chunks": built.get("chunks", 0),
        "cached": bool(built.get("cached")),
    }


@register_tool(
    "get_document_insight",
    description=(
        "Return a summary of the whole document, by its relative path from "
        "<available_documents>. Use it when the question needs document-wide "
        "coverage, because the retrieved context only shows matching fragments. "
        "The summary is cached, so asking again for the same document is cheap."
    ),
    args_schema=GetDocumentInsightArgs,
    max_output_chars=INSIGHT_TOOL_MAX_CHARS,
)
def get_document_insight_handler(args: GetDocumentInsightArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``get_document_insight`` tool."""
    return _document_insight(args.path, ctx, refresh=args.refresh)
