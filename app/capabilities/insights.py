"""Capability: Insights — cached per-document summaries.

Borrowed from Open Notebook's *Insight* concept: instead of re-reading a whole
document every time, we compute a summary once, cache it on disk, and reuse it as
a cheap, citable piece of context.

Short documents are summarized in one pass; long ones use map-reduce over their
indexed chunks. The cache is invalidated by the file content hash, so it follows
edits automatically.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client.http import models

from app.core.config import (
    CACHE_HASH_LEN,
    INDEX_DIR,
    MAX_TOKENS,
    QDRANT_COLLECTION,
    SCROLL_PAGE_SIZE_LARGE,
)
from app.core.prompts import (
    build_insight_map_prompt,
    build_insight_reduce_prompt,
    build_insight_single_prompt,
)
from app.core.scope import normalize_root
from app.ingestion.folder import file_hash
from app.reasoning.generation import _generate, prompt_char_budget
from app.retrieval.store import get_client

INSIGHT_DIR = INDEX_DIR / "insights"


def _cache_path(root: str, rel_path: str) -> Path:
    root_key = hashlib.md5(root.encode("utf-8")).hexdigest()[:CACHE_HASH_LEN]
    file_key = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:CACHE_HASH_LEN]
    return INSIGHT_DIR / f"{root_key}_{file_key}.json"


def _load_cache(root: str, rel_path: str) -> dict | None:
    path = _cache_path(root, rel_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _save_cache(root: str, rel_path: str, record: dict) -> None:
    path = _cache_path(root, rel_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def remove_insight(scope: str, rel_path: str) -> bool:
    """Drop the cached insight of one document (no-op when never computed).

    Called when a file is removed from a folder so the cache does not keep
    summaries for documents that no longer exist.
    """
    path = _cache_path(normalize_root(scope), rel_path)
    if not path.exists():
        return False
    path.unlink(missing_ok=True)
    return True


def _file_chunks(root: str, rel_path: str) -> list[dict]:
    """All indexed chunks of one file, in document order."""
    qfilter = models.Filter(
        must=[
            models.FieldCondition(key="root", match=models.MatchValue(value=root)),
            models.FieldCondition(key="path", match=models.MatchValue(value=rel_path)),
        ]
    )
    client = get_client()
    points: list = []
    offset = None
    # Page through the whole file: a single ``limit`` would silently truncate a
    # document with more chunks than one page, and a truncated document yields a
    # confidently wrong summary.
    while True:
        page, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=SCROLL_PAGE_SIZE_LARGE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
            scroll_filter=qfilter,
        )
        points.extend(page)
        if offset is None:
            break

    def order(point) -> int:
        chunk_id = (point.payload or {}).get("chunk_id", "")
        try:
            return int(chunk_id.rsplit(":", 1)[1])
        except (IndexError, ValueError):
            return 0

    return [p.payload or {} for p in sorted(points, key=order)]


def _group(texts: list[str], max_chars: int) -> list[str]:
    """Pack successive texts into groups of at most ``max_chars`` characters."""
    groups: list[str] = []
    current = ""
    for text in texts:
        candidate = f"{current}\n\n{text}".strip() if current else text
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            groups.append(current)
        current = text
    if current:
        groups.append(current)
    return groups


def _compose(title: str, chunks: list[dict]) -> str:
    """Summarize a document: one pass when it fits the model, map-reduce otherwise.

    Both budgets come from the generation chain's smallest context window, so a
    bigger model still gets a single call and an unknown model degrades to the
    safe default instead of overflowing.
    """
    full_text = "\n\n".join(chunk.get("text", "") for chunk in chunks)
    single_budget = prompt_char_budget(MAX_TOKENS["insight_single"])
    if len(full_text) <= single_budget:
        return _generate(build_insight_single_prompt(title, full_text), max_tokens=MAX_TOKENS["insight_single"])

    map_budget = prompt_char_budget(MAX_TOKENS["insight_map"])
    groups = _group([chunk.get("text", "") for chunk in chunks], map_budget)
    partials = [
        _generate(build_insight_map_prompt(title, group), max_tokens=MAX_TOKENS["insight_map"])
        for group in groups
    ]
    return _generate(build_insight_reduce_prompt(title, partials), max_tokens=MAX_TOKENS["insight_reduce"])


def summarize_source(scope: str, rel_path: str, force: bool = False) -> dict:
    """Return a cached or freshly computed insight for one document."""
    root = normalize_root(scope)
    abs_path = Path(root) / rel_path
    if not abs_path.exists():
        return {"error": f"file not found: {rel_path}"}

    current_hash = file_hash(abs_path)
    cached = _load_cache(root, rel_path)
    if cached and cached.get("file_hash") == current_hash and not force:
        return {**cached, "cached": True}

    chunks = _file_chunks(root, rel_path)
    if not chunks:
        return {"error": "no indexed chunks for this file", "path": rel_path}

    title = Path(rel_path).stem
    summary = _compose(title, chunks)
    record = {
        "path": rel_path,
        "title": title,
        "file_hash": current_hash,
        "summary": summary,
        "chunks": len(chunks),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_cache(root, rel_path, record)
    return {**record, "cached": False}


def get_insight(scope: str, rel_path: str) -> dict | None:
    """Return the cached insight only (no LLM call)."""
    root = normalize_root(scope)
    cached = _load_cache(root, rel_path)
    if not cached:
        return None
    abs_path = Path(root) / rel_path
    if abs_path.exists() and cached.get("file_hash") == file_hash(abs_path):
        return {**cached, "stale": False}
    return {**cached, "stale": True}


def list_insights(scope: str) -> list[dict]:
    """Which files in the scope already have a (fresh or stale) insight."""
    from app.capabilities.sources import list_sources

    root = normalize_root(scope)
    output = []
    for item in list_sources(scope):
        cached = _load_cache(root, item["path"])
        if cached:
            abs_path = Path(root) / item["path"]
            stale = not abs_path.exists() or cached.get("file_hash") != file_hash(abs_path)
            output.append(
                {
                    "path": item["path"],
                    "title": item["title"],
                    "updated_at": cached.get("updated_at"),
                    "stale": stale,
                }
            )
    return output