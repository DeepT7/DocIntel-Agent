"""One-off migration: append-only embedding JSONL -> SQLite embedding cache.

The index used to keep every embedding it had ever computed in
``data/index/embeddings_cache.jsonl`` and parse the whole file on each run. The
vectors now live in the ``embedding_cache`` table, keyed by ``sha256(text)``, and
are read per chunk. This script copies the JSONL into that table so existing work
is not re-sent to the embedding API.

Idempotent: rows are ``INSERT OR REPLACE`` on ``(text_hash, model)``, so running
it twice changes nothing. The JSONL file is left in place; delete it by hand once
the migration is verified (the new code never reads it).

Usage::

    python -m app.scripts.migrate_embedding_cache [--dry-run] [--delete-jsonl]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import INDEX_DIR
from app.retrieval.embedding_cache_store import get_embedding_cache


def migrate(
    jsonl_path: Path,
    db_path: Path,
    *,
    dry_run: bool = False,
    batch_size: int = 500,
) -> dict:
    """Copy every record of ``jsonl_path`` into the SQLite cache at ``db_path``."""
    if not jsonl_path.exists():
        return {"error": f"not found: {jsonl_path}", "read": 0, "written": 0}

    cache = get_embedding_cache(db_path)
    before = cache.count()
    read = skipped = written = 0
    batch: list[tuple[str, list[float], str]] = []

    def flush() -> None:
        nonlocal written, batch
        if not batch or dry_run:
            batch = []
            return
        for model in {model for _, _, model in batch}:
            rows = [(text, vector) for text, vector, m in batch if m == model]
            written += cache.put_many(rows, model)
        batch = []

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            read += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            text = record.get("text")
            vector = record.get("embedding")
            model = record.get("model")
            if not text or not vector or not model:
                skipped += 1
                continue
            batch.append((text, vector, model))
            if len(batch) >= batch_size:
                flush()
    flush()

    return {
        "jsonl": str(jsonl_path),
        "db": str(db_path),
        "read": read,
        "skipped": skipped,
        "written": 0 if dry_run else written,
        "rows_before": before,
        "rows_after": before if dry_run else cache.count(),
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=INDEX_DIR / "embeddings_cache.jsonl",
        help="legacy append-only cache file",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=INDEX_DIR / "metadata.sqlite3",
        help="SQLite database that holds the file state and the new cache",
    )
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    parser.add_argument(
        "--delete-jsonl",
        action="store_true",
        help="remove the legacy file after a successful import",
    )
    args = parser.parse_args(argv)

    result = migrate(args.jsonl, args.db, dry_run=args.dry_run)
    for key, value in result.items():
        print(f"{key}: {value}")

    if result.get("error"):
        return 1
    if args.delete_jsonl and not args.dry_run and not result.get("error"):
        args.jsonl.unlink(missing_ok=True)
        print(f"deleted: {args.jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
