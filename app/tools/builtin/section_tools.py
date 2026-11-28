"""Section tools: ``list_sections`` and ``read_section``.

``read_section`` matches the model's reference in pure Python and bounds its
output: above ``SECTION_READ_MAX_CHARS`` it returns the intro plus child sections
(or a flagged truncation for a leaf), so the registry's blind cap never fires.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import SECTION_READ_MAX_CHARS
from app.core.sections import flatten_sections, render_outline
from app.tools.builtin.section_match import match_section
from app.retrieval.retrieve import document_outline, section_chunks
from app.tools.base import ToolContext
from app.tools.registry import register_tool

# Room left in the "outline" mode for the intro before the budget is spent.
_INTRO_SHARE = 0.35


# --------------------------------------------------------------------------- #
# Pipeline helpers (deterministic)
# --------------------------------------------------------------------------- #
def _doc_paths(ctx: ToolContext) -> list[str]:
    """Documents in play this turn (an explicit set, or every indexed file)."""
    extra = getattr(ctx, "extra", {}) or {}
    paths = [str(p) for p in (extra.get("doc_paths") or []) if p]
    if paths:
        return paths
    if not ctx.scope_dir:
        return []
    from app.capabilities.registry import list_cards

    return [
        str(card.get("path"))
        for card in list_cards(ctx.scope_dir)
        if card.get("path")
    ]


def _resolve_doc(value: str, available: list[str]) -> str:
    """Full relative path for a document name the model wrote."""
    wanted = (value or "").strip()
    if not wanted:
        return available[0] if len(available) == 1 else ""
    if wanted in available:
        return wanted
    for path in available:
        if Path(path).name == wanted or Path(path).stem == wanted:
            return path
    lowered = wanted.lower()
    hits = [p for p in available if Path(p).name.lower() == lowered]
    return hits[0] if len(hits) == 1 else ""


def _section_chunk_text(chunks: list[dict]) -> tuple[str, int]:
    """Concatenated chunk text and its size, in reading order."""
    parts = [str(chunk.get("text") or "").strip() for chunk in chunks]
    body = "\n\n".join(part for part in parts if part)
    return body, len(body)


def _subtree_chars(scope: str | None, path: str, section_id: str, limit: int) -> int:
    """Character size of a section subtree (used to size the children list)."""
    chunks = section_chunks(
        scope, path, [section_id], limit=limit, include_descendants=True
    )
    return _section_chunk_text(chunks)[1]


def _children_of(tree: list[dict], section_id: str) -> list[dict]:
    """Direct children of ``section_id`` in the outline tree."""
    stack = list(tree or [])
    while stack:
        node = stack.pop()
        if str(node.get("id") or "") == section_id:
            return list(node.get("children") or [])
        stack.extend(node.get("children") or [])
    return []


def _doc_entry(path: str) -> dict:
    return {"doc": path, "file_name": Path(path).name}


# --------------------------------------------------------------------------- #
# Agent tool: list_sections(doc)
# --------------------------------------------------------------------------- #
class ListSectionsArgs(BaseModel):
    """Arguments for ``list_sections``; ``doc`` is optional when one is in play."""

    doc: str | None = Field(
        default=None,
        description="File name of the document (omit when a single document is selected).",
    )


@register_tool(
    "list_sections",
    description=(
        "List the sections of a document in reading order, as an indented outline "
        "with each section id and number. Metadata only. Call it when you need a "
        "section id before read_section, or when read_section reported an "
        "ambiguous/unknown reference."
    ),
    args_schema=ListSectionsArgs,
    max_output_chars=6000,
)
def list_sections_handler(args: ListSectionsArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``list_sections`` tool."""
    available = _doc_paths(ctx)
    if not available:
        return {"error": "No documents available in the selected scope.", "sections": []}
    path = _resolve_doc(args.doc or "", available)
    if not path:
        return {
            "error": "Document not found.",
            "doc": args.doc,
            "documents": [_doc_entry(p) for p in available],
        }
    try:
        outline = document_outline(ctx.scope_dir, path)
    except Exception as error:  # never crash the answer turn
        return {"error": f"{type(error).__name__}: {error}", "doc": path}
    tree = outline.get("tree") or []
    sections = flatten_sections(tree)
    return {
        **_doc_entry(path),
        "title": outline.get("title") or path,
        "outline": render_outline(tree),
        "count": len(sections),
        "sections": [
            {
                "id": s.get("id"),
                "number": s.get("number"),
                "title": s.get("title"),
                "has_number": bool(s.get("number")),
                "breadcrumb": s.get("breadcrumb") or s.get("title"),
            }
            for s in sections
        ],
        "hint": (
            "Call read_section with an id or number from this list. A section whose "
            "has_number is false has no printed number: refer to it by id."
        ),
    }


# --------------------------------------------------------------------------- #
# Agent tool: read_section(doc, section)
# --------------------------------------------------------------------------- #
class ReadSectionArgs(BaseModel):
    """Arguments for ``read_section``.

    ``section`` takes whatever the user named: a section id, a number in any
    language ("4.1", "chương 4", "第4章"), or the section title.
    """

    section: str = Field(
        ...,
        description=(
            "Section to read: an id ('s4.1'), a number ('4.1', 'chương 4', "
            "'第4章'), or a title ('Experimental Setup')."
        ),
    )
    doc: str | None = Field(
        default=None,
        description="File name of the document (omit when a single document is selected).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description=(
            "Character offset into the section text. When a previous read was "
            "cut off (truncated: true), pass the returned next_offset to continue."
        ),
    )


@register_tool(
    "read_section",
    description=(
        "Read one section of a document in full, including its subsections and any "
        "tables inside it. Call it when the question targets a specific section and "
        "the context does not already contain that section completely, or when the "
        "context is cut off mid-section. If the section is very large it returns "
        "the intro plus a list of subsections to read next instead of the full text."
    ),
    args_schema=ReadSectionArgs,
    max_output_chars=16000,
)
def read_section_handler(args: ReadSectionArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``read_section`` tool."""
    available = _doc_paths(ctx)
    if not available:
        return {"error": "No documents available in the selected scope."}
    path = _resolve_doc(args.doc or "", available)
    if not path:
        return {
            "error": "Document not found.",
            "doc": args.doc,
            "documents": [_doc_entry(p) for p in available],
        }
    try:
        outline = document_outline(ctx.scope_dir, path)
    except Exception as error:  # never crash the answer turn
        return {"error": f"{type(error).__name__}: {error}", "doc": path}
    tree = outline.get("tree") or []
    sections = flatten_sections(tree)
    if not sections:
        return {
            "error": "This document has no indexed section outline.",
            **_doc_entry(path),
        }

    matched = match_section(args.section, sections)
    if not matched.get("ok"):
        return {**matched, **_doc_entry(path)}

    section = matched["section"]
    section_id = section["id"]
    budget = int(SECTION_READ_MAX_CHARS)
    try:
        chunks = section_chunks(
            ctx.scope_dir,
            path,
            [section_id],
            limit=200,
            include_descendants=True,
        )
    except Exception as error:  # never crash the answer turn
        return {"error": f"{type(error).__name__}: {error}", **_doc_entry(path)}
    body, size = _section_chunk_text(chunks)
    offset = min(max(0, int(args.offset or 0)), size)
    remaining = body[offset:]

    header = {
        **_doc_entry(path),
        "section": section_id,
        "number": section.get("number"),
        "title": section.get("title"),
        "match": matched.get("match"),
        "chars": size,
        "offset": offset,
    }

    # A single window per call keeps every response bounded, whatever the section
    # size. When the body does not fit the window and the section has children,
    # offer them instead of handing out an arbitrary slice of a huge parent.
    if len(remaining) <= budget and offset == 0:
        return {**header, "mode": "full", "text": body, "chunks": len(chunks)}

    children = _children_of(tree, section_id)
    if offset == 0 and children:
        intro_body = remaining[: int(budget * _INTRO_SHARE)].rsplit("\n", 1)[0]
        entries = []
        for child in children:
            child_id = str(child.get("id") or "")
            entries.append(
                {
                    "id": child_id,
                    "number": child.get("number") or "",
                    "title": child.get("title") or "",
                    "has_number": bool(child.get("number")),
                    "chars": _subtree_chars(ctx.scope_dir, path, child_id, 200),
                }
            )
        return {
            **header,
            "mode": "outline",
            "intro": intro_body,
            "children": entries,
            "next": (
                "This section is large. Call read_section again with one of the "
                "child ids above to read that subsection in full."
            ),
        }

    # Leaf (or a continuation): hand out the next window and the offset to resume
    # from, so a long section is fully readable across several calls.
    window = remaining[:budget]
    cut = window.rsplit("\n", 1)[0] if "\n" in window else window
    end = offset + len(cut)
    truncated = end < size
    result = {
        **header,
        "mode": "truncated" if truncated else "full",
        "text": cut,
        "truncated": truncated,
    }
    if truncated:
        result["next_offset"] = end
        result["hint"] = (
            "This is one window of a longer section. Call read_section again with "
            "the same section and next_offset to read the rest."
        )
    return result
