"""Tests for index maintenance: scope prune, TTL prune and orphan cleanup."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.indexing.metadata import MetadataCache
from app.indexing.scanner import file_meta

FILE_ID = "e" * 32


class _Env:
    """A temp metadata cache plus temp registry/insights dirs."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cache = MetadataCache(self.root / "meta.sqlite3")
        self.registry = self.root / "registry"
        self.insights = self.root / "insights"
        self.registry.mkdir()
        self.insights.mkdir()

    def add_file(self, scope: str, rel_path: str, *, updated_at: float | None = None):
        path = self.root / "scope" / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("hello", encoding="utf-8")
        meta = file_meta(self.root / "scope", rel_path)
        self.cache.mark_indexed(scope, meta, "hash", 1, "17")
        if updated_at is not None:
            with self.cache._db() as conn:
                conn.execute(
                    "UPDATE file_state SET updated_at = ? WHERE scope = ? AND rel_path = ?",
                    (updated_at, scope, rel_path),
                )

    def registry_file(self, scope: str) -> Path:
        from app.capabilities.registry import _registry_path

        path = Path(_registry_path(scope))
        path = self.registry / path.name
        path.write_text("{}", encoding="utf-8")
        return path

    def cleanup(self):
        self._tmp.cleanup()


def _patched(env: _Env):
    return [
        patch("app.indexing.maintenance._cache", return_value=env.cache),
        patch("app.indexing.maintenance.INSIGHTS_DIR", env.insights),
        patch("app.capabilities.registry.REGISTRY_DIR", env.registry),
    ]


class PruneScopeTest(unittest.TestCase):
    def test_prune_scope_removes_rows_registry_and_insights(self):
        from app.indexing import maintenance

        env = _Env()
        try:
            scope = str(env.root / "scope")
            env.add_file(scope, "a.md")
            reg = env.registry_file(scope)
            from app.indexing.maintenance import _scope_key

            insight = env.insights / f"{_scope_key(scope)}_deadbeef.json"
            insight.write_text("{}", encoding="utf-8")

            patches = _patched(env)
            for p in patches:
                p.start()
            try:
                with patch(
                    "app.ingestion.qdrant_index.remove_paths", return_value=1
                ):
                    result = maintenance.prune_scope(scope)
            finally:
                for p in patches:
                    p.stop()

            self.assertEqual(result["registry"], 1)
            self.assertEqual(result["insights"], 1)
            self.assertFalse(reg.exists())
            self.assertFalse(insight.exists())
            self.assertEqual(env.cache.rows(scope), {})
            self.assertIsNone(env.cache.scope_state(scope))
        finally:
            env.cleanup()


class TtlTest(unittest.TestCase):
    def test_ttl_disabled_does_nothing(self):
        from app.indexing import maintenance

        env = _Env()
        try:
            env.add_file(str(env.root / "scope"), "a.md")
            with patch("app.indexing.maintenance._cache", return_value=env.cache):
                result = maintenance.prune_stale_scopes(ttl_days=0)
            self.assertEqual(result["pruned"], [])
            self.assertEqual(result["skipped"], "ttl_disabled")
        finally:
            env.cleanup()

    def test_old_scope_is_pruned_recent_kept(self):
        from app.indexing import maintenance

        env = _Env()
        try:
            old = str(env.root / "old")
            recent = str(env.root / "recent")
            env.add_file(old, "a.md", updated_at=time.time() - 100 * 86400)
            env.add_file(recent, "b.md", updated_at=time.time())
            with patch("app.indexing.maintenance._cache", return_value=env.cache):
                result = maintenance.prune_stale_scopes(ttl_days=30, dry_run=True)
            pruned = {entry["scope"] for entry in result["pruned"]}
            self.assertEqual(pruned, {old})
        finally:
            env.cleanup()


class OrphanTest(unittest.TestCase):
    def test_orphan_registry_and_insights_removed(self):
        from app.indexing import maintenance

        env = _Env()
        try:
            live = str(env.root / "live")
            env.add_file(live, "a.md")
            live_reg = env.registry_file(live)
            dead_reg = env.registry / "deadbeef.json"
            dead_reg.write_text("{}", encoding="utf-8")
            orphan_insight = env.insights / "deadbeef_0000.json"
            orphan_insight.write_text("{}", encoding="utf-8")

            patches = _patched(env)
            for p in patches:
                p.start()
            try:
                result = maintenance.prune_orphans()
            finally:
                for p in patches:
                    p.stop()

            self.assertIn("deadbeef.json", result["registry"])
            self.assertTrue(live_reg.exists())
            self.assertFalse(dead_reg.exists())
            self.assertFalse(orphan_insight.exists())
        finally:
            env.cleanup()


if __name__ == "__main__":
    unittest.main()
