"""Whole-document summary tool: ``get_document_insight``."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.capabilities.insights import get_insight, summarize_source
from app.core.config import INSIGHT_TOOL_MAX_CHARS
from app.core.scope import normalize_root
from app.tools.base import ToolContext
from app.tools.registry import register_tool


class GetDocumentInsightArgs(BaseModel):
    """Arguments for ``get_document_insight`` (document path and refresh flag)."""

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
    """Return a cached summary when fresh, otherwise build one."""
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
