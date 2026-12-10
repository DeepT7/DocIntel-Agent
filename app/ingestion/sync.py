"""Incremental folder sync: metadata diff -> re-index only what changed."""

import json
import logging
from pathlib import Path

from qdrant_client import models

from app.core.config import (
    CACHE_PRUNE_MIN_EXTRA,
    CACHE_PRUNE_RATIO,
    DOCS_DIR,
    INDEX_VERSION,
    QDRANT_COLLECTION,
)
from app.core.scope import normalize_root
from app.ingestion.identity import file_hash
from app.ingestion.qdrant_index import (
    _ensure_collection,
    _serialized,
    cache_line_count,
    index_paths_detailed,
    prune_cache,
    remove_paths,
)
from app.retrieval.store import get_client

logger = logging.getLogger(__name__)


def _resolve_root(root: Path) -> Path:
    """Never create an arbitrary folder from a mistyped path (only DOCS_DIR)."""
    root = Path(root)
    if not root.is_dir():
        if root == Path(DOCS_DIR):
            root.mkdir(parents=True, exist_ok=True)
        else:
            raise FileNotFoundError(f"Folder not found: {root.as_posix()}")
    return root


def _classify_changes(cache, scope: str, cached: dict, files: dict, diff) -> tuple[dict[str, str], list[str]]:
    """Hash files that mtime/size flagged; keep only real content changes."""
    hashes: dict[str, str] = {}
    changed: list[str] = []
    for rel_path in diff.changed:
        meta = files[rel_path]
        digest = file_hash(Path(meta.abs_path))
        hashes[rel_path] = digest
        row = cached.get(rel_path)
        if (
            row
            and row.get("content_hash") == digest
            and row.get("status") == "indexed"
            and row.get("index_version") == INDEX_VERSION
        ):
            cache.mark_seen(scope, meta, digest)
            continue
        changed.append(rel_path)
    return hashes, changed


def _group_by_path(chunks: list[dict]) -> dict[str, list[dict]]:
    chunks_by_path: dict[str, list[dict]] = {}
    for chunk in chunks:
        chunks_by_path.setdefault(chunk["path"], []).append(chunk)
    return chunks_by_path


def _sync_outlines(root: Path, hashes: dict, chunks_by_path: dict, deleted: list[str]) -> dict:
    """Refresh each Document Card's outline tree; never let cards break indexing."""
    try:
        from app.capabilities.registry import sync_outlines

        return sync_outlines(root, hashes, chunks_by_path, deleted)
    except Exception as error:
        logger.warning("could not update document outlines: %s", error)
        return {"updated": 0, "deleted": 0, "error": str(error)}


def _remove_insights(root: Path, deleted: list[str]) -> None:
    """Drop cached insights of documents removed from the folder."""
    try:
        from app.capabilities.insights import remove_insight

        for rel_path in deleted:
            remove_insight(str(root), rel_path)
    except Exception as error:
        logger.warning("could not remove cached insights: %s", error)


def _prune_cache_after_heal(client, stats: dict) -> None:
    """Threshold-based cache cleanup, skipped when a heal wrote nothing.

    Pruning after an incomplete self-heal would delete the vectors the heal needs.
    """
    if stats.get("self_healed") and not stats.get("chunks_reindexed"):
        stats["cache_prune_skipped"] = "self_heal_incomplete"
        return
    live_count = client.count(collection_name=QDRANT_COLLECTION).count
    cached_count = cache_line_count()
    if cached_count > live_count * CACHE_PRUNE_RATIO + CACHE_PRUNE_MIN_EXTRA:
        stats["cache_pruned"] = prune_cache()["removed"]


def _self_heal_reason(
    client,
    rows: dict,
    changed: list[str],
    scope: str | None = None,
) -> str | None:
    """Why a "nothing changed" diff actually lost vectors, or None."""
    if not changed:
        cache_looks_indexed = False
        expected_points = 0
        stale_files: list[str] = []
        for rel_path, row in rows.items():
            if row.get("status") != "indexed":
                continue
            cache_looks_indexed = True
            expected_points += int(row.get("chunk_count") or 0)
            stale_files.append(rel_path)
        if not cache_looks_indexed:
            return None
    else:
        # Pending changes exist; still count the store to catch partial data loss.
        expected_points = sum(
            int(row.get("chunk_count") or 0)
            for row in rows.values()
            if row.get("status") == "indexed"
        )

    count_filter = (
        models.Filter(
            must=[models.FieldCondition(key="root", match=models.MatchValue(value=scope))]
        )
        if scope
        else None
    )
    live = client.count(
        collection_name=QDRANT_COLLECTION,
        count_filter=count_filter,
    ).count
    if live == 0 and expected_points > 0:
        return f"store is empty but cache expects {expected_points} points"
    if live < expected_points:
        missing = expected_points - live
        return (
            f"store has {live} of {expected_points} expected points "
            f"({missing} missing)"
        )
    return None


@_serialized
def sync_folder(root: Path = DOCS_DIR, reset: bool = False, auto_prune: bool = True) -> dict:
    """Scan ``root`` and index only new/changed files (metadata-first)."""
    from app.indexing.metadata import get_cache
    from app.indexing.scanner import snapshot

    root = _resolve_root(root)
    scope = normalize_root(root)
    client = get_client()
    cache = get_cache()

    if reset:
        # Order matters: clear the cache BEFORE dropping the points it points at,
        # so a crash cannot leave an empty store trusted forever.
        cache.clear()

    recreated = _ensure_collection(client, reset=reset)

    # Mechanism 1: metadata only (no file contents are opened here).
    files = snapshot(root)
    cached = cache.rows(scope)
    diff = cache.diff(scope, files, INDEX_VERSION, force=reset or recreated)

    # Self-heal: the physical store is the source of truth; an empty/shrunken
    # collection forces a rebuild from the embedding cache.
    heal_reason = _self_heal_reason(client, cached, diff.changed, scope=scope)
    if heal_reason and not (reset or recreated):
        logger.warning("sync: store out of sync with the index cache, re-indexing (%s)", heal_reason)
        diff = cache.diff(scope, files, INDEX_VERSION, force=True)

    # Mechanism 2: the hash confirms which "maybe changed" files really changed.
    hashes, changed = _classify_changes(cache, scope, cached, files, diff)

    deleted = diff.deleted
    if deleted:
        remove_paths(deleted)
        _remove_insights(root, deleted)

    chunks, embeddings_computed, failed = index_paths_detailed(root, changed)
    chunks_by_path = _group_by_path(chunks)

    indexed = [rel_path for rel_path in changed if rel_path not in failed]
    cache.mark_indexed_many(
        scope,
        [
            (
                files[rel_path],
                hashes[rel_path],
                len(chunks_by_path.get(rel_path, [])),
                INDEX_VERSION,
            )
            for rel_path in indexed
        ],
    )
    for rel_path, message in failed.items():
        cache.mark_error(scope, files.get(rel_path), rel_path, message, INDEX_VERSION)
    for rel_path in indexed:
        if not chunks_by_path.get(rel_path):
            logger.warning("no extractable text in %s (scanned/image PDF?)", rel_path)
    if deleted:
        cache.remove(scope, deleted)

    # Refresh each Document Card's outline tree so Chat reads from the RAM registry.
    changed_hashes = {rel_path: hashes[rel_path] for rel_path in indexed}
    stats_cards = _sync_outlines(root, changed_hashes, chunks_by_path, deleted)

    stats = {
        "files": len(files),
        "changed": len(changed),
        "deleted": len(deleted),
        "chunks_reindexed": len(chunks),
        "embeddings_computed": embeddings_computed,
        "outlines": stats_cards,
        "failed": failed,
    }
    if heal_reason and not (reset or recreated):
        stats["self_healed"] = heal_reason

    cache.set_scope_state(
        scope,
        scanned=True,
        synced=True,
        stats=json.dumps(stats, ensure_ascii=False),
    )

    if auto_prune:
        _prune_cache_after_heal(client, stats)
    return stats
