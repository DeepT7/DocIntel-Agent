"""Folder-based knowledge base: ingest local documents into Qdrant incrementally.

This module is the public entry point for folder ingestion. The implementation
is split by responsibility:

- ``identity``     stable file ids, point ids and content hashes;
- ``chunking``     blocks -> chunk records (section tree, captions, splitting);
- ``qdrant_index`` collection schema, embedding cache, upsert/delete, pruning;
- ``sync``         metadata-first incremental folder sync.

The names below are re-exported so existing callers
(``from app.ingestion.folder import file_hash, index_paths, ...``) and
``python -m app.ingestion.folder`` keep working unchanged.

Design
------
- The **file-state cache** in ``app.indexing.metadata`` records size, mtime and a
  content hash per file, so the next sync knows which files were added,
  modified or deleted.
- Only changed files are re-chunked and re-embedded. Embeddings are cached by
  chunk-text hash in SQLite, so unchanged text is reused instead of re-sent to the
  API. Stale cache rows are pruned automatically once they outgrow the index.
- Every chunk gets a **deterministic point id** (uuid5 of its chunk_id) and the
  file's chunks share a ``file_id``. On modify/delete we drop all points for that
  ``file_id`` first and then re-add the new ones, so nothing goes stale.

Result: adding/editing one note re-embeds only the chunks that actually changed.
"""

import argparse
from pathlib import Path

from app.core.config import DOCS_DIR
from app.ingestion.chunking import build_chunks_for_file
from app.ingestion.identity import file_hash, file_id_for, point_id_for
from app.ingestion.qdrant_index import (
    BATCH_SIZE,
    CACHE_PATH,
    INDEX_LOCK,
    index_paths,
    index_paths_detailed,
    remove_paths,
)
from app.ingestion.sync import sync_folder

__all__ = [
    "BATCH_SIZE",
    "CACHE_PATH",
    "INDEX_LOCK",
    "build_chunks_for_file",
    "file_hash",
    "file_id_for",
    "index_paths",
    "index_paths_detailed",
    "point_id_for",
    "remove_paths",
    "sync_folder",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync a local document folder into Qdrant.")
    parser.add_argument("--root", default=str(DOCS_DIR), help="Folder to ingest")
    parser.add_argument("--reset", action="store_true", help="Rebuild the collection from scratch")
    args = parser.parse_args()

    print("sync:", sync_folder(Path(args.root), reset=args.reset))


if __name__ == "__main__":
    main()