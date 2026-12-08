"""Capability: a document's outline and whole-section reads."""

from app.core.config import SECTION_CHUNKS_LIMIT
from app.retrieval.retrieve import document_outline, section_chunks


def outline(scope: str, path: str) -> dict:
    """Title + canonical section tree of one document."""
    return document_outline(scope, path)


def section(
    scope: str,
    path: str,
    section_ids: str | list[str],
    limit: int = SECTION_CHUNKS_LIMIT,
    include_descendants: bool = True,
) -> list[dict]:
    """Every chunk of one or more sections, in reading order."""
    return section_chunks(
        scope,
        path,
        section_ids,
        limit=limit,
        include_descendants=include_descendants,
    )
