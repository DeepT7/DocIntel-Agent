"""Page/slide reader: the ``read_page`` agent tool (PDF/PPTX only)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import (
    PAGE_READ_MAX_CHARS,
    PAGE_READ_MAX_PAGES,
    PAGE_TOOL_MAX_CHARS,
)
from app.retrieval.retrieve import page_chunks
from app.tools.base import ToolContext
from app.tools.builtin.section_tools import _doc_entry, _doc_paths, _resolve_doc
from app.tools.registry import register_tool

# Keep the rendered body safely under PAGE_TOOL_MAX_CHARS so the outer
# _truncate never slices mid-chunk; leave room for JSON metadata.
MAX_BODY_CHARS = PAGE_READ_MAX_CHARS
MAX_PAGES_PER_CALL = PAGE_READ_MAX_PAGES


def _collect_bounded(
    chunks: list[dict], budget: int
) -> tuple[str, list[int], list[int]]:
    """Join chunk text up to ``budget`` chars; return (body, pages_read, remaining_pages)."""
    parts: list[str] = []
    pages_read: list[int] = []
    remaining: list[int] = []
    used = 0
    overflowed = False
    for chunk in chunks:
        text = str(chunk.get("text") or "").strip()
        page = chunk.get("page")
        if not text:
            continue
        cost = len(text) + (2 if parts else 0)
        if overflowed or used + cost > budget:
            overflowed = True
            if isinstance(page, int) and page not in remaining:
                remaining.append(page)
            continue
        parts.append(text)
        used += cost
        if isinstance(page, int) and page not in pages_read:
            pages_read.append(page)
    return "\n\n".join(parts), sorted(pages_read), sorted(remaining)


class ReadPageArgs(BaseModel):
    """Arguments for the ``read_page`` tool."""

    doc_id: str = Field(
        ...,
        description="A PDF or PPTX document: file name, stem, or relative path.",
    )
    pages: list[int] = Field(
        ...,
        min_length=1,
        max_length=MAX_PAGES_PER_CALL,
        description=(
            "1-indexed PDF pages or PPTX slides to read (1 to 10 pages per call). "
            "Pass several values for non-consecutive pages, e.g. [3, 50]. "
            "Non-paginated formats are not supported."
        ),
    )


@register_tool(
    "read_page",
    description=(
        f"Read all text, table stubs, and image stubs from the given PDF pages or "
        f"PPTX slides (1-indexed; up to {MAX_PAGES_PER_CALL} pages per call, "
        "non-consecutive pages allowed). Not supported for unpaginated formats "
        "(DOCX, MD, HTML, TXT); for those, use list_sections and read_section instead."
    ),
    args_schema=ReadPageArgs,
    max_output_chars=PAGE_TOOL_MAX_CHARS,
)
def read_page_handler(args: ReadPageArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``read_page`` tool."""
    available = _doc_paths(ctx)
    if not available:
        return {"error": "No documents available in the selected scope."}
    path = _resolve_doc(args.doc_id or "", available)
    if not path:
        return {
            "error": "Document not found.",
            "doc": args.doc_id,
            "documents": [_doc_entry(p) for p in available],
        }

    suffix = Path(path).suffix.lower()
    if suffix not in (".pdf", ".pptx"):
        label = suffix.lstrip(".").upper() or "Document"
        return {
            "error": (
                f"Document '{args.doc_id}' ({label}) has no fixed page numbers. "
                "Use list_sections and read_section to navigate it instead."
            ),
            "reason": "unpaginated_format",
            "doc": path,
            "suggested_tools": ["list_sections", "read_section"],
        }

    pages = sorted({int(page) for page in args.pages if isinstance(page, int) and page > 0})
    if not pages:
        return {
            "error": "No valid pages given. Pages must be positive integers.",
            **_doc_entry(path),
        }

    chunks = page_chunks(ctx.scope_dir, path, pages)
    if not chunks:
        return {
            **_doc_entry(path),
            "pages": pages,
            "chunks": 0,
            "text": "",
            "hint": (
                "No indexed content on these pages. They may be blank or "
                "image-only, or the document may not have been fully indexed yet."
            ),
        }

    body, read_pages, remaining = _collect_bounded(chunks, MAX_BODY_CHARS)
    result = {
        **_doc_entry(path),
        "pages": pages,
        "page_unit": "slide" if suffix == ".pptx" else "page",
        "chunks": len(chunks),
        "text": body,
    }
    if remaining:
        result.update(
            truncated=True,
            pages_returned=read_pages,
            remaining_pages=remaining,
            hint=(
                "Output truncated at the configured limit. Call read_page again "
                f"with pages={remaining[:1]} (and later ones) to continue."
            ),
        )
    return result
