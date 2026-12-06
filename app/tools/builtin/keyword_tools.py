"""Agent tool: ``search_text`` — literal substring lookup over the indexed chunks.

``vector_search`` fuses dense + sparse BM25, but BM25 is tokenized: ``[29]``
becomes ``29`` and matches ``29%``/``page 29``/``2029`` as well. For exact
labels, citation markers, or codes (``ALG-3``, ``QĐ-123/2025``) that is noise,
not a hit. This tool deliberately does **not** use ``MatchText``: it scrolls the
scope's payloads (text only, no vectors) and applies a case-insensitive Python
substring match, which is exact by construction and needs no re-index.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.config import KEYWORD_SEARCH_LIMIT, settings
from app.core.scope import normalize_root
from app.retrieval.store import get_client
from app.tools.base import ToolContext
from app.tools.registry import register_tool

# Only the fields a hit needs: enough to name the location and quote it.
_PAYLOAD_FIELDS = [
    "chunk_id",
    "path",
    "section_id",
    "section_title_clean",
    "section_heading",
    "chunk_type",
    "text",
]

# Characters around the match kept as the snippet.
_SNIPPET_RADIUS = 120


def _snippet(text: str, needle: str, radius: int = _SNIPPET_RADIUS) -> str:
    """The matched span with a little context, ellipsised at the cut edges."""
    index = text.lower().find(needle)
    if index < 0:
        return ""
    start = max(0, index - radius)
    end = min(len(text), index + len(needle) + radius)
    snippet = " ".join(text[start:end].split())
    if start > 0:
        snippet = f"…{snippet}"
    if end < len(text):
        snippet = f"{snippet}…"
    return snippet


def _matches(text: str, needle: str) -> bool:
    """Case-insensitive literal substring test (stop words are ordinary text)."""
    return needle in text.lower()


class SearchTextArgs(BaseModel):
    """Arguments for ``search_text``.

    ``query`` is a literal lookup, not a natural-language question — pass the
    short identifier itself (``[29]``, ``CoG``, ``ALG-3``, ``QĐ-123/2025``).
    """

    query: str = Field(
        ...,
        description=(
            "Literal text to find (case-insensitive). Pass whatever you expect the "
            "documents to contain verbatim: a word, phrase, name, number, symbol, "
            "or code. Quoted substrings match exactly, so keep it to the text you "
            "expect on the page rather than a rephrased question."
        ),
    )
    doc: str | None = Field(
        default=None,
        description="Optional file name to restrict the lookup to one document.",
    )
    limit: int = Field(
        default=KEYWORD_SEARCH_LIMIT,
        ge=1,
        le=50,
        description="Maximum number of matching chunks to return.",
    )


@register_tool(
    "search_text",
    description=(
        "Find chunks whose text contains a given literal string, ignoring case. "
        "Unlike vector search (semantic) and BM25 (tokenised), this matches the "
        "raw substring exactly, so pass the text as it would appear in the "
        "document: any word, phrase, name, number, symbol, or code. Use it "
        "whenever exact wording matters or semantic search did not surface the "
        "passage. Returns each hit with its path, section and a short snippet."
    ),
    args_schema=SearchTextArgs,
    max_output_chars=6000,
)
def search_text_handler(args: SearchTextArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``search_text`` tool (no embeddings, no VLM)."""
    needle = (args.query or "").strip()
    if not needle:
        return {"error": "Empty query.", "matches": []}
    if not ctx.scope_dir:
        return {"error": "No folder selected.", "matches": []}

    from qdrant_client.http import models

    from app.core.config import QDRANT_COLLECTION

    must = [
        models.FieldCondition(
            key="root", match=models.MatchValue(value=normalize_root(ctx.scope_dir))
        )
    ]
    wanted_doc = (args.doc or "").strip()
    if wanted_doc:
        must.append(
            models.FieldCondition(
                key="path",
                match=models.MatchValue(value=wanted_doc),
            )
        )

    needle_lower = needle.lower()
    limit = max(1, int(args.limit))
    scan_cap = max(limit * settings.retrieval.keyword_scan_factor, 500)

    client = get_client()
    matches: list[dict] = []
    seen: set[str] = set()
    scanned = 0
    next_offset = None
    truncated = False

    while scanned < scan_cap:
        points, next_offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=min(256, scan_cap - scanned),
            offset=next_offset,
            with_payload=_PAYLOAD_FIELDS,
            with_vectors=False,
            scroll_filter=models.Filter(must=must),
        )
        if not points:
            break
        for point in points:
            scanned += 1
            payload = point.payload or {}
            text = str(payload.get("text") or "")
            if not text or not _matches(text, needle_lower):
                continue
            chunk_id = str(payload.get("chunk_id") or "")
            if chunk_id and chunk_id in seen:
                continue
            if chunk_id:
                seen.add(chunk_id)
            matches.append(
                {
                    "chunk_id": chunk_id or None,
                    "path": payload.get("path"),
                    "section_id": payload.get("section_id"),
                    "section_title": payload.get("section_title_clean")
                    or payload.get("section_heading"),
                    "chunk_type": payload.get("chunk_type", "text"),
                    "snippet": _snippet(text, needle.lower()),
                }
            )
            if len(matches) >= limit:
                truncated = next_offset is not None or len(points) > 0
                break
        if len(matches) >= limit or next_offset is None:
            break

    if next_offset is not None and len(matches) >= limit:
        truncated = True

    return {
        "query": needle,
        "count": len(matches),
        "scanned": scanned,
        "truncated": truncated,
        "matches": matches,
    }
