"""SQLite embedding cache (keyed by sha256 text, float32 vectors, batched lookups)."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from array import array
from contextlib import contextmanager
from pathlib import Path

_PACK = "f"  # float32: what every embedding provider returns

# SQLite caps placeholders per statement, so chunk lookups and inserts.
_PARAM_BATCH = 500

# This module creates its own table so the cache works before any sync has run.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    text_hash  TEXT    NOT NULL,
    model      TEXT    NOT NULL,
    dim        INTEGER NOT NULL,
    embedding  BLOB    NOT NULL,
    created_at REAL    NOT NULL,
    PRIMARY KEY (text_hash, model)
);
CREATE INDEX IF NOT EXISTS idx_embedding_cache_model
    ON embedding_cache(model);
"""


def text_hash(text: str) -> str:
    """Stable hex digest used as the cache key for one chunk text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _pack(vector: list[float]) -> tuple[bytes, int]:
    values = array(_PACK, vector)
    return values.tobytes(), len(values)


def _unpack(blob: bytes, dim: int) -> list[float]:
    values = array(_PACK)
    values.frombytes(blob)
    return list(values[:dim])


class EmbeddingCache:
    """SQLite store for deterministic chunk embeddings (one connection per call)."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                conn.executescript(_SCHEMA)
        finally:
            conn.close()

    @contextmanager
    def _db(self):
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ read
    def get_many(self, texts: list[str], model: str) -> dict[str, list[float]]:
        """Vectors already cached for ``texts`` under ``model`` (missing are absent)."""
        wanted = {text_hash(text): text for text in texts if text}
        if not wanted:
            return {}
        hashes = list(wanted)
        found: dict[str, list[float]] = {}
        with self._db() as conn:
            for start in range(0, len(hashes), _PARAM_BATCH):
                batch = hashes[start : start + _PARAM_BATCH]
                placeholders = ",".join("?" * len(batch))
                rows = conn.execute(
                    f"SELECT text_hash, dim, embedding FROM embedding_cache "
                    f"WHERE model = ? AND text_hash IN ({placeholders})",
                    (model, *batch),
                ).fetchall()
                for digest, dim, blob in rows:
                    text = wanted.get(digest)
                    if text is not None:
                        found[text] = _unpack(blob, dim)
        return found

    def count(self, model: str | None = None) -> int:
        with self._db() as conn:
            if model:
                return conn.execute(
                    "SELECT COUNT(*) FROM embedding_cache WHERE model = ?", (model,)
                ).fetchone()[0]
            return conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]

    def live_hashes(self, model: str | None = None) -> set[str]:
        """Every cached ``text_hash`` (optionally for one model)."""
        with self._db() as conn:
            if model:
                rows = conn.execute(
                    "SELECT text_hash FROM embedding_cache WHERE model = ?", (model,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT text_hash FROM embedding_cache").fetchall()
        return {row[0] for row in rows}

    # ----------------------------------------------------------------- write
    def put_many(self, items: list[tuple[str, list[float]]], model: str) -> int:
        """Store ``(text, vector)`` pairs; returns the number of rows written."""
        if not items:
            return 0
        now = time.time()
        rows = []
        for text, vector in items:
            blob, dim = _pack(vector)
            rows.append((text_hash(text), model, dim, blob, now))
        with self._db() as conn:
            for start in range(0, len(rows), _PARAM_BATCH):
                conn.executemany(
                    "INSERT OR REPLACE INTO embedding_cache "
                    "(text_hash, model, dim, embedding, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    rows[start : start + _PARAM_BATCH],
                )
        return len(rows)

    def prune(self, live: set[str], model: str | None = None) -> dict:
        """Delete rows whose ``text_hash`` is not in ``live`` (in batches to limit lock time)."""
        before = self.count(model)
        dead = list(self.live_hashes(model) - set(live))
        if not dead:
            return {"cache_before": before, "cache_after": before, "removed": 0}

        removed = 0
        with self._db() as conn:
            for start in range(0, len(dead), _PARAM_BATCH):
                batch = dead[start : start + _PARAM_BATCH]
                placeholders = ",".join("?" * len(batch))
                where = f"text_hash IN ({placeholders})"
                params: tuple = tuple(batch)
                if model:
                    where = f"model = ? AND {where}"
                    params = (model, *batch)
                cursor = conn.execute(
                    f"DELETE FROM embedding_cache WHERE {where}", params
                )
                removed += cursor.rowcount or 0
        return {
            "cache_before": before,
            "cache_after": self.count(model),
            "removed": removed,
        }


_CACHES: dict[str, EmbeddingCache] = {}


def get_embedding_cache(db_path: str | Path) -> EmbeddingCache:
    """One instance per database file (the instance is stateless)."""
    key = str(Path(db_path))
    cached = _CACHES.get(key)
    if cached is None:
        cached = _CACHES[key] = EmbeddingCache(db_path)
    return cached
