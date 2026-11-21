"""Retrieval-side node: section-locked + vector retrieval with a score gate."""

import re
from pathlib import Path

from app.core.config import (
    DEFAULT_TOP_K,
    MAX_SECTION_CHUNKS,
    MAX_SECTION_DOCS,
    SCORE_THRESHOLD,
    SECTION_CAP_FLOOR,
    SECTION_PER_DOC_FLOOR,
)
from app.core.models import RAGState
from app.core.sections import flatten_sections
from app.core.tracing import observe, update_current_span
from app.reasoning.section_router import resolve_section
from app.retrieval.retrieve import (
    document_outline,
    section_chunks,
    table_chunks,
    vector_search,
)
from app.tools.builtin.table_tools import extract_table_references

_SECTION_REF_RE = re.compile(
    # Explicit structural word + number (English/Vietnamese accelerator).
    r"\b(?:section|sections|subsection|chapter|mục|phần|chương)\s+"
    r"([A-Za-z]?\d+(?:\.\d+)*)"
    # Dotted number: 4.1, A.1, B.2.3 (not a model version like GPT-4.1).
    r"|(?<![A-Za-z0-9_-])([A-Za-z]?\d+(?:\.\d+)+)(?![A-Za-z0-9])"
    # Bare number, including CJK adjacency ("第4章"), but not a model version
    # ("GPT-4", "GPT-4.1", "model4"). The resolver validates the actual section.
    r"|(?<![A-Za-z0-9_.-])(\d+)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _section_references(query: str) -> list[str]:
    """Distinct section numbers named by the message, in order ("4", "4.1")."""
    refs: list[str] = []
    for match in _SECTION_REF_RE.finditer(query or ""):
        ref = next((group for group in match.groups() if group), "")
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def _normalize_doc_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _mentions_doc(query: str, path: str) -> bool:
    normalized = _normalize_doc_text(query)
    if not normalized:
        return False
    stem = _normalize_doc_text(Path(path).stem)
    name = _normalize_doc_text(Path(path).name)
    return bool(
        (stem and stem in normalized) or (name and name in normalized)
    )


def _query_is_doc_specific(query: str, path: str, all_paths: list[str]) -> bool:
    """True when the query does not name a different document."""
    return not any(
        other != path and _mentions_doc(query, other) for other in all_paths
    )


@observe("retrieve_node", as_type="retriever")
def retrieve_node(state: RAGState) -> dict:
    query = state.get("standalone_query") or state["query"]
    scope = state.get("scope")
    doc_paths = state.get("doc_paths")
    top_k = state.get("top_k") or DEFAULT_TOP_K

    # Canonical section filter: resolve structural ids per focused document. The
    # tree comes from the RAM-cached Document Card, so this adds one utility LLM
    # call per document (capped) but no Qdrant scroll. A parent id returns its
    # whole subtree; table chunks share their section's id.
    section_locks: dict[str, list[str]] = {}
    locked_chunk_ids: set[str] = set()
    results: list[dict] = []
    focus_paths = doc_paths[:MAX_SECTION_DOCS] if doc_paths else []
    router_queries = state.get("queries") or []

    # Explicit "Table N" references are a metadata lookup, so they are fetched
    # first and locked: the requested table is guaranteed to reach the answer
    # even when its stub does not rank well for the surrounding wording.
    table_refs = extract_table_references(query)
    if table_refs:
        for chunk in table_chunks(scope, table_refs, paths=doc_paths):
            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id in locked_chunk_ids:
                continue
            if chunk_id:
                locked_chunk_ids.add(chunk_id)
            results.append(chunk)
            if len(results) >= MAX_SECTION_CHUNKS:
                break
    # Best-effort comparison mapping: the router emits one rewritten query per
    # side, in the same order as target_doc_ids. Use it only when the counts line
    # up AND the queries are distinct; some models return the same mixed query
    # twice, and pairing that with each document would lock the wrong sections.
    section_queries = (
        router_queries
        if (
            len(focus_paths) > 1
            and len(router_queries) == len(focus_paths)
            and len(set(router_queries)) == len(router_queries)
            and all(
                _query_is_doc_specific(query, path, focus_paths)
                for query, path in zip(router_queries, focus_paths)
            )
        )
        else None
    )
    # Fallback comparison mapping when the router did not return usable per-side
    # queries. Section numbers are ordered as they appear in the message and are
    # paired with the ordered target documents. This handles the common
    # "section 4 of the first paper / section 3 of the second" shape without
    # guessing when the counts do not line up.
    if len(focus_paths) > 1 and not section_queries:
        refs = _section_references(query)
        if len(refs) == len(focus_paths):
            section_queries = [f"section {ref}" for ref in refs]
        elif len(refs) == 1:
            section_queries = [query] * len(focus_paths)
        elif len(refs) > 1:
            focus_paths = []
    if focus_paths:
        # Reserve room for vector retrieval when there are documents beyond the
        # section-resolution cap, then split the rest evenly across focused docs.
        # A wide comparison must not let the first huge chapter consume every
        # context slot.
        section_cap = MAX_SECTION_CHUNKS
        if doc_paths and len(doc_paths) > MAX_SECTION_DOCS:
            section_cap = max(MAX_SECTION_CHUNKS - top_k, SECTION_CAP_FLOOR)
        per_doc_budget = max(SECTION_PER_DOC_FLOOR, section_cap // len(focus_paths))
        for index, path in enumerate(focus_paths):
            outline = document_outline(scope, path)
            sections = flatten_sections(outline.get("tree") or [])
            section_query = section_queries[index] if section_queries else query
            section_ids = resolve_section(
                section_query, outline.get("title") or path, sections
            )
            if not section_ids:
                continue
            chunks = section_chunks(
                scope,
                path,
                section_ids,
                limit=section_cap,
                include_descendants=True,
            )
            if not chunks:
                continue
            section_locks[path] = section_ids
            added = 0
            for chunk in chunks:
                chunk_id = chunk.get("chunk_id")
                if chunk_id and chunk_id in locked_chunk_ids:
                    continue
                if chunk_id:
                    locked_chunk_ids.add(chunk_id)
                results.append(chunk)
                added += 1
                if added >= per_doc_budget or len(results) >= MAX_SECTION_CHUNKS:
                    break

    # Documents without a resolved section (or beyond the cap) keep vector
    # retrieval. A whole-folder question (doc_paths=None) never section-locks.
    unlocked_paths = (
        [path for path in doc_paths if path not in section_locks]
        if doc_paths
        else None
    )
    need_vector = not doc_paths or bool(unlocked_paths)
    if need_vector and len(results) < MAX_SECTION_CHUNKS:
        # Router sub-queries: run each, then merge (dedup by chunk_id). This is
        # the "decompose a comparison into per-side queries" step.
        queries = router_queries
        if len(queries) > 1:
            merged: list[dict] = []
            seen: set[str] = set(locked_chunk_ids)
            for sub_query in queries:
                for chunk in vector_search(
                    sub_query, top_k=top_k, scope=scope, paths=unlocked_paths
                ):
                    chunk_id = chunk.get("chunk_id")
                    if chunk_id and chunk_id in seen:
                        continue
                    if chunk_id:
                        seen.add(chunk_id)
                    merged.append(chunk)
            vector_results = merged[: top_k * len(queries)]
        else:
            vector_results = vector_search(
                query, top_k=top_k, scope=scope, paths=unlocked_paths
            )

        seen = set(locked_chunk_ids)
        for chunk in vector_results:
            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id in seen:
                continue
            if chunk_id:
                seen.add(chunk_id)
            results.append(chunk)
            if len(results) >= MAX_SECTION_CHUNKS:
                break

    # Deterministic relevance gate (replaces the former LLM grade node). Locked
    # chunks — section resolutions and explicit "Table N" hits — are exactly what
    # the user asked for and always pass; the vector remainder must clear the
    # cosine threshold so weak tail hits do not pad the answer context.
    relevant = [
        chunk
        for chunk in results
        if chunk.get("chunk_id") in locked_chunk_ids
        or (chunk.get("semantic_score") or chunk.get("score", 0.0)) >= SCORE_THRESHOLD
    ]

    update_current_span(
        output=[
            {"chunk_id": r.get("chunk_id"), "title": r.get("title"), "score": round(r.get("score", 0.0), 4)}
            for r in relevant
        ],
        query=query,
        scope=scope,
        doc_paths=doc_paths,
        num_chunks=len(results),
        num_relevant=len(relevant),
        score_threshold=SCORE_THRESHOLD,
        section_locks=section_locks,
        table_refs=table_refs,
    )
    return {
        "retrieved_chunks": relevant,
        "section_locks": section_locks,
        "section_locked_chunk_ids": sorted(locked_chunk_ids),
    }
