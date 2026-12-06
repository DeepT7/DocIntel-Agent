"""Qdrant collection management and the single-file write path.

The full sync, the background watcher worker and the HTTP layer all use
``index_paths`` / ``remove_paths``, so a file is indexed exactly the same way no
matter what triggered it. Embeddings are cached by text hash in SQLite, so
unchanged text is reused instead of being re-sent to the embedding API.
"""

import functools
import threading
from pathlib import Path
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.config import (
    DENSE_VECTOR_NAME,
    EMBED_BATCH_SIZE,
    EMBEDDING_DIM,
    INDEX_DIR,
    QDRANT_COLLECTION,
    SCROLL_PAGE_SIZE,
    SPARSE_MODEL,
    SPARSE_VECTOR_NAME,
    UPSERT_BATCH_SIZE,
)
from app.ingestion.chunking import build_chunks_for_file
from app.ingestion.identity import file_id_for, point_id_for
from app.ingestion.raw_assets import remove_raw_assets
from app.retrieval.embedding_cache_store import get_embedding_cache, text_hash
from app.retrieval.embeddings import embed_texts, record_model
from app.retrieval.store import get_client

# Deterministic embeddings now live next to the file state, in SQLite.
CACHE_DB_PATH = INDEX_DIR / "metadata.sqlite3"

# Re-exported under the original name: the canonical value lives in config.
BATCH_SIZE = EMBED_BATCH_SIZE

# One writer at a time: the watcher worker and an explicit /api/sync can overlap,
# and the embedded Qdrant client is shared by the whole process. RLock so
# sync_folder -> index_paths / remove_paths can nest.
INDEX_LOCK = threading.RLock()


def _serialized(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with INDEX_LOCK:
            return fn(*args, **kwargs)

    return wrapper


# --------------------------------------------------------------------------- #
# Collection schema
# --------------------------------------------------------------------------- #
def _ensure_collection(client: QdrantClient, reset: bool = False) -> bool:
    """Ensure the collection exists with the current schema.

    Returns True when the points were actually invalidated and must be rebuilt
    (an explicit ``reset``, or a schema change on an EMPTY collection), so the
    caller can force a full re-index.

    A schema change (dense dim / missing sparse vector) on a NON-EMPTY
    collection is an ambiguous, destructive situation: the collection holds
    thousands of vectors that would be silently dropped. That must be an
    explicit ``--reset`` decision, never an automatic side effect of a sync (a
    running server would discover it mid-request). So it raises instead of
    deleting, and the message says exactly how to rebuild.
    """
    collections = [c.name for c in client.get_collections().collections]
    exists = QDRANT_COLLECTION in collections
    recreated = False

    if exists and reset:
        client.delete_collection(collection_name=QDRANT_COLLECTION)
        exists = False
        recreated = True

    if exists:
        params = client.get_collection(QDRANT_COLLECTION).config.params
        dense = params.vectors if isinstance(params.vectors, dict) else {}
        sparse = params.sparse_vectors if isinstance(params.sparse_vectors, dict) else {}
        dense_ok = DENSE_VECTOR_NAME in dense and dense[DENSE_VECTOR_NAME].size == EMBEDDING_DIM
        sparse_ok = SPARSE_VECTOR_NAME in sparse
        if not (dense_ok and sparse_ok):
            # A dense-dim change (new embedding model) or a missing sparse vector
            # (upgrade to native hybrid) invalidates the stored points.
            count = client.count(collection_name=QDRANT_COLLECTION).count
            if count > 0:
                raise RuntimeError(
                    "Qdrant collection "
                    f"'{QDRANT_COLLECTION}' schema no longer matches the "
                    "current embedding setup (dense dim / sparse vector) but it "
                    f"still holds {count} points. Refusing to delete them "
                    "automatically. Rebuild explicitly with "
                    "`python -m app.ingestion.folder --reset`, or point at a "
                    "fresh store via DOCINTEL_STORE__QDRANT_PATH."
                )
            print(
                "collection schema changed (dense dim / sparse vector) on an "
                "empty collection; recreating it"
            )
            client.delete_collection(collection_name=QDRANT_COLLECTION)
            exists = False
            recreated = True

    if not exists:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=EMBEDDING_DIM, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        # A brand-new (empty) collection means nothing is stored: the caller
        # must re-index regardless of what the file-state cache remembers.
        recreated = True
    return recreated


def _delete_file_points(client: QdrantClient, file_id: str) -> None:
    client.delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=models.Filter(
            must=[models.FieldCondition(key="file_id", match=models.MatchValue(value=file_id))]
        ),
    )


# --------------------------------------------------------------------------- #
# Chunk -> point
# --------------------------------------------------------------------------- #
def _chunk_payload(chunk: dict) -> dict:
    """The payload stored with a point (retrieval reads these fields)."""
    return {
        "chunk_id": chunk["chunk_id"],
        "file_id": chunk["file_id"],
        "root": chunk["root"],
        "path": chunk["path"],
        "url": chunk["url"],
        "title": chunk["title"],
        "file_name": chunk.get("file_name"),
        "section_heading": chunk["section_heading"],
        "section_level": chunk.get("section_level", 1),
        "section_depth": chunk.get("section_depth", 1),
        "breadcrumbs": chunk.get("breadcrumbs", []),
        "breadcrumb_levels": chunk.get("breadcrumb_levels", []),
        "section_id": chunk["section_id"],
        "section_ancestors": chunk.get("section_ancestors", []),
        "section_titles": chunk.get("section_titles", []),
        "section_depths": chunk.get("section_depths", []),
        "section_numbers": chunk.get("section_numbers", []),
        "section_title_clean": chunk.get("section_title_clean"),
        "section_number": chunk.get("section_number", ""),
        "raw_heading": chunk.get("raw_heading"),
        "chunk_type": chunk.get("chunk_type", "text"),
        "context_header": chunk.get("context_header"),
        "doc_type": chunk["doc_type"],
        "char_count": chunk["char_count"],
        "text": chunk["text"],
        "page": chunk.get("page"),
        "caption": chunk.get("caption"),
        "table_number": chunk.get("table_number"),
        "asset_id": chunk.get("asset_id"),
        "asset_path": chunk.get("asset_path"),
        "headers": chunk.get("headers"),
        "row_count": chunk.get("row_count"),
    }


def _chunk_point(chunk: dict, embeddings: dict[str, list[float]]) -> models.PointStruct:
    """A point carrying both the dense and the BM25 sparse vector.

    Qdrant's client encodes the sparse vector from the text (via fastembed); the
    collection applies IDF when scoring.
    """
    return models.PointStruct(
        id=point_id_for(chunk["chunk_id"]),
        vector={
            DENSE_VECTOR_NAME: embeddings[chunk["text"]],
            SPARSE_VECTOR_NAME: models.Document(text=chunk["text"], model=SPARSE_MODEL),
        },
        payload=_chunk_payload(chunk),
    )


# --------------------------------------------------------------------------- #
# Embed + upsert
# --------------------------------------------------------------------------- #
def _embed_chunks(chunks: list[dict]) -> int:
    """Embed chunks whose text is not cached yet, then upsert all of them.

    Only the vectors this run needs are read back from SQLite (a batched
    ``IN (...)`` on the text-hash key), so a one-file re-index no longer parses
    the whole cache into RAM. Vectors embedded here are written immediately, so
    a crash mid-run leaves earlier batches usable.
    """
    if not chunks:
        return 0

    model = record_model()
    cache = get_embedding_cache(CACHE_DB_PATH)
    embeddings = cache.get_many([chunk["text"] for chunk in chunks], model)
    pending = [chunk for chunk in chunks if chunk["text"] not in embeddings]

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        vectors = embed_texts([chunk["text"] for chunk in batch])
        cache.put_many(list(zip([c["text"] for c in batch], vectors)), model)
        for chunk, vector in zip(batch, vectors):
            embeddings[chunk["text"]] = vector

    points = [_chunk_point(chunk, embeddings) for chunk in chunks]
    client = get_client()
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points[start : start + UPSERT_BATCH_SIZE],
        )
    return len(pending)


# --------------------------------------------------------------------------- #
# Public single-file operations
# --------------------------------------------------------------------------- #
@_serialized
def remove_paths(rel_paths: Iterable[str]) -> int:
    """Drop every vector that belongs to the given relative file paths."""
    paths = list(dict.fromkeys(rel_paths))
    if not paths:
        return 0
    client = get_client()
    _ensure_collection(client)
    for rel_path in paths:
        _delete_file_points(client, file_id_for(rel_path))
        remove_raw_assets(rel_path)
    return len(paths)


@_serialized
def index_paths(root: Path, rel_paths: Iterable[str]) -> tuple[list[dict], int]:
    """Index specific files (delete stale points, chunk, embed, upsert).

    Returns ``(chunks, embeddings_computed)``. This is the single-file entry
    point used by the watcher; it never scans the rest of the folder.

    A file that cannot be parsed (password-protected PDF, corrupt bytes, bad
    encoding) is skipped and reported in ``errors`` instead of aborting the
    whole batch, so one broken document never blocks the rest of the folder.
    """
    chunks, embeddings_computed, _ = index_paths_detailed(root, rel_paths)
    return chunks, embeddings_computed


@_serialized
def index_paths_detailed(
    root: Path, rel_paths: Iterable[str]
) -> tuple[list[dict], int, dict[str, str]]:
    """Like ``index_paths`` but also returns ``{rel_path: error}`` for failures."""
    root = Path(root)
    client = get_client()
    _ensure_collection(client)

    chunks: list[dict] = []
    errors: dict[str, str] = {}
    for rel_path in dict.fromkeys(rel_paths):
        path = root / rel_path
        if not path.is_file():
            continue
        try:
            file_chunks = build_chunks_for_file(root, path)
        except Exception as error:
            errors[rel_path] = _describe_parse_error(error)
            print(f"warning: could not index {rel_path}: {errors[rel_path]}")
            continue
        _delete_file_points(client, file_id_for(rel_path))
        chunks.extend(file_chunks)

    embeddings_computed = _embed_chunks(chunks)
    return chunks, embeddings_computed, errors


def _describe_parse_error(error: Exception) -> str:
    message = str(error).strip()
    return message or type(error).__name__


# --------------------------------------------------------------------------- #
# Embedding-cache maintenance
# --------------------------------------------------------------------------- #
def _live_text_hashes(client) -> set[str]:
    """Text digests of every chunk currently in the collection.

    Only ``text`` is read from each payload, and it is hashed on the fly, so the
    full text never has to be kept in memory at once.
    """
    live: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=["text"],
            with_vectors=False,
        )
        for point in points:
            text = (point.payload or {}).get("text")
            if text:
                live.add(text_hash(text))
        if offset is None:
            break
    return live


def prune_cache() -> dict:
    """Drop cached vectors the current index no longer references.

    The cache is keyed by text hash (not by file), so after files are deleted or
    their text changes the old rows linger. Deleting them is one indexed
    ``DELETE`` per batch — no file rewrite, no JSON parse.
    """
    cache = get_embedding_cache(CACHE_DB_PATH)
    return cache.prune(_live_text_hashes(get_client()), record_model())


def cache_line_count() -> int:
    """Number of cached vectors (name kept for the caller's prune threshold)."""
    return get_embedding_cache(CACHE_DB_PATH).count(record_model())
