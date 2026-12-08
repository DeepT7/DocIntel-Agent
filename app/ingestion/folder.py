"""Folder ingestion entry point: public re-exports and the CLI."""

import argparse
from pathlib import Path

from app.core.config import DOCS_DIR
from app.ingestion.chunking import build_chunks_for_file
from app.ingestion.identity import file_hash, file_id_for, point_id_for
from app.ingestion.qdrant_index import (
    BATCH_SIZE,
    INDEX_LOCK,
    index_paths,
    index_paths_detailed,
    remove_paths,
)
from app.ingestion.sync import sync_folder

__all__ = [
    "BATCH_SIZE",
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