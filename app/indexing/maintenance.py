"""Index maintenance: prune stale scopes and orphaned registry/insight files.

Three modes, all sharing ``prune_scope``:

* manual prune       — ``POST /api/prune?scope=...`` drops one folder's data.
* automatic prune    — ``prune_stale_scopes`` drops scopes unused past a TTL.
* orphan cleanup     — ``prune_orphans`` drops registry/insight files with no scope.

``prune_scope`` is idempotent: it only touches what that folder owns (Qdrant
points, raw table/image assets, file_state/scope_state rows, its registry file and
its insights), and a missing scope is a no-op.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from app.core.config import (
    CACHE_HASH_LEN,
    INDEX_DIR,
    SCOPE_TTL_DAYS,
)
from app.core.scope import normalize_root

INSIGHTS_DIR = INDEX_DIR / "insights"
REGISTRY_DIR = INDEX_DIR / "registry"


def _cache():
    from app.indexing.metadata import get_cache

    return get_cache()


def _registry_dir() -> Path:
    # Import lazily so this module stays importable without the registry stack.
    from app.capabilities.registry import REGISTRY_DIR as registry_dir

    return registry_dir


def _scope_key(scope: str) -> str:
    return hashlib.md5(normalize_root(scope).encode("utf-8")).hexdigest()[:CACHE_HASH_LEN]


def _scope_registry_path(scope: str) -> Path:
    from app.capabilities.registry import _registry_path

    return _registry_path(normalize_root(scope))


def prune_scope(scope: str = "", *, keep_documents: bool = False) -> dict:
    """Drop every index artefact owned by one folder."""
    root = normalize_root(scope)
    key = _scope_key(root)
    cache = _cache()
    removed = {"files": 0, "registry": 0, "insights": 0}

    rows = cache.rows(root)
    rel_paths = list(rows)

    if not keep_documents and rel_paths:
        from app.ingestion.qdrant_index import remove_paths

        removed["files"] = remove_paths(rel_paths)
        cache.remove(root, rel_paths)

    registry_path = _scope_registry_path(root)
    if registry_path.exists():
        registry_path.unlink(missing_ok=True)
        removed["registry"] = 1
        try:
            from app.capabilities.registry import _CACHE as _REG_CACHE

            _REG_CACHE.pop(str(registry_path), None)
        except Exception:
            pass

    if INSIGHTS_DIR.exists():
        for path in INSIGHTS_DIR.glob(f"{key}_*.json"):
            path.unlink(missing_ok=True)
            removed["insights"] += 1

    if not keep_documents:
        cache.remove_scope_state(root)
        cache.remove(root, rel_paths)
    return removed


def _scope_last_used(scope_state: dict, file_rows: list[dict]) -> float:
    """Most recent activity timestamp for a scope (0 when never recorded)."""
    stamps = [
        scope_state.get("last_scan_at") or 0.0,
        scope_state.get("last_sync_at") or 0.0,
    ]
    stamps.extend(row.get("updated_at") or 0.0 for row in file_rows)
    return max(stamps) if stamps else 0.0


def prune_stale_scopes(*, ttl_days: float | None = None, dry_run: bool = False) -> dict:
    """Drop scopes whose last activity is older than ``ttl_days``.

    Skipped entirely when ``ttl_days`` is None or <= 0, so the auto path is opt-in.
    """
    days = SCOPE_TTL_DAYS if ttl_days is None else ttl_days
    if not days or days <= 0:
        return {"pruned": [], "skipped": "ttl_disabled"}

    cache = _cache()
    cutoff = time.time() - days * 86400
    pruned: list[dict] = []
    for scope in cache.scopes():
        last_used = _scope_last_used(
            cache.scope_state(scope) or {}, list(cache.rows(scope).values())
        )
        if last_used == 0.0 or last_used >= cutoff:
            continue
        if not dry_run:
            prune_scope(scope)
        pruned.append({"scope": scope, "last_used": last_used})
    return {"pruned": pruned, "cutoff": cutoff, "dry_run": dry_run}


def prune_orphans() -> dict:
    """Drop registry/insight files whose scope no longer exists."""
    cache = _cache()
    live = set(cache.scopes())
    live_keys = {_scope_key(scope) for scope in live}
    removed = {"registry": [], "insights": []}

    for path in _registry_dir().glob("*.json"):
        if path.stem not in live_keys:
            path.unlink(missing_ok=True)
            removed["registry"].append(path.name)

    if INSIGHTS_DIR.exists():
        for path in INSIGHTS_DIR.glob("*.json"):
            if path.stem.split("_", 1)[0] not in live_keys:
                path.unlink(missing_ok=True)
                removed["insights"].append(path.name)

    return removed


def _effective_ttl_days() -> float:
    """User setting (app state) when positive, else the config default."""
    try:
        from app import app_state

        stored = app_state.get_settings().get("auto_clean_days")
        if isinstance(stored, int) and stored > 0:
            return float(stored)
    except Exception:
        pass
    return float(SCOPE_TTL_DAYS or 0)


def run_auto_prune() -> dict:
    """Entry point called at startup: TTL prune + orphan cleanup."""
    outcome = prune_stale_scopes(ttl_days=_effective_ttl_days())
    outcome["orphans"] = prune_orphans()
    return outcome

