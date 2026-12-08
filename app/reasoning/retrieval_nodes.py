"""Retrieval node: explicit-table lookup plus vector search gated by ``SCORE_THRESHOLD``."""

from app.core.config import (
    DEFAULT_TOP_K,
    MAX_SECTION_CHUNKS,
    SCORE_THRESHOLD,
)
from app.core.models import RAGState
from app.core.tracing import observe, update_current_span
from app.retrieval.retrieve import table_chunks, vector_search
from app.tools.builtin.table_tools import extract_table_references


@observe("retrieve_node", as_type="retriever")
def retrieve_node(state: RAGState) -> dict:
    query = state.get("standalone_query") or state["query"]
    scope = state.get("scope")
    doc_paths = state.get("doc_paths")
    top_k = state.get("top_k") or DEFAULT_TOP_K

    locked_chunk_ids: set[str] = set()
    results: list[dict] = []

    # Explicit "Table N" references are locked in first so they always reach the answer.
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

    # Vector retrieval: merge per-side sub-queries when the router split a comparison.
    if len(results) < MAX_SECTION_CHUNKS:
        queries = state.get("queries") or []
        if len(queries) > 1:
            merged: list[dict] = []
            seen: set[str] = set(locked_chunk_ids)
            for sub_query in queries:
                for chunk in vector_search(
                    sub_query, top_k=top_k, scope=scope, paths=doc_paths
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
                query, top_k=top_k, scope=scope, paths=doc_paths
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

    # Relevance gate: locked chunks always pass; the rest must clear the cosine threshold.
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
        table_refs=table_refs,
    )
    return {"retrieved_chunks": relevant}
