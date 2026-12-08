"""Page/slide reader: the ``read_page`` agent tool (PDF/PPTX only)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from app.retrieval.retrieve import page_chunks
from app.tools.base import ToolContext
from app.tools.builtin.section_tools import _doc_entry, _doc_paths, _resolve_doc
from app.tools.registry import register_tool


class ReadPageArgs(BaseModel):
    """Arguments for the ``read_page`` tool."""

    doc_id: str = Field(
        ...,
        description="A PDF or PPTX document: file name, stem, or relative path.",
    )
    pages: list[int] = Field(
        ...,
        description=(
            "1-index PDF pages or PPTX slides to read. Pass serveral values for "
            "non-consecutive pages, e.g. ''[3, 50]''. Non-paginated formats are not supported."
        ),
    )


@register_tool(
    "read_page",
    description=(
        "Read all text, table stubs, and image stubs from a PDF the given pages/slides "
        "(1-indexed; non-consecutive pages allowed). Not supported for unpaginated "
        "formats (DOCX, MD, HTML, TXT); for those, use list_sections and "
        "read_section instead."
    ),
    args_schema=ReadPageArgs,
    max_output_chars=16000,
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

    chunks = page_chunks(ctx.scope_dir, path, pages)  # Adjust limit as needed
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

    body = "\n\n".join(
        str(chunk.get("text") or "").strip()
        for chunk in chunks
        if str(chunk.get("text") or "").strip()
    )
    return {
        **_doc_entry(path),
        "pages": pages,
        "page_unit": "slide" if suffix == ".pptx" else "page",
        "chunks": len(chunks),
        "text": body,
    }
