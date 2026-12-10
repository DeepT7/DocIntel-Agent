"""Regression tests for the embedded-store safety fixes.

Covers the failure that produced 160 context-free benchmark answers:

* the vector store was empty while the file-state cache still claimed every file
  was indexed, so ``sync_folder`` computed ``changed = 0`` and never recovered;
* ``_ensure_collection`` used to delete a populated collection silently when the
  embedding schema changed.

No Qdrant client or embedding model is loaded: every collaborator is mocked, so
the suite runs in milliseconds (a real embedded client pulls in onnxruntime and
OOM-kills a small WSL VM).

Run with::

    python -m unittest tests.test_store_safety -v
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.indexing.metadata import Diff
from app.ingestion import qdrant_index, sync


class SelfHealReasonTest(unittest.TestCase):
    """``_self_heal_reason`` compares the live point count with the cache."""

    ROWS = {
        "a.md": {"status": "indexed", "chunk_count": 3},
        "b.md": {"status": "indexed", "chunk_count": 2},
    }

    def _client(self, count: int) -> mock.Mock:
        client = mock.Mock()
        client.count.return_value = mock.Mock(count=count)
        return client

    def test_empty_store_is_detected(self):
        reason = sync._self_heal_reason(self._client(0), self.ROWS, changed=[])
        self.assertIn("empty", reason)

    def test_complete_store_is_not_flagged(self):
        self.assertIsNone(sync._self_heal_reason(self._client(5), self.ROWS, changed=[]))

    def test_shrunken_store_reports_missing(self):
        reason = sync._self_heal_reason(self._client(3), self.ROWS, changed=[])
        self.assertIn("2 missing", reason)

    def test_nothing_indexed_is_never_flagged(self):
        self.assertIsNone(sync._self_heal_reason(self._client(0), {}, changed=[]))

    def test_count_is_filtered_by_scope_for_multiscope_collections(self):
        counts_by_scope = {"/docs/a": 0, "/docs/b": 50}

        def fake_count(*, collection_name, count_filter=None):
            if count_filter is None:
                return mock.Mock(count=sum(counts_by_scope.values()))
            scope_val = count_filter.must[0].match.value
            return mock.Mock(count=counts_by_scope.get(scope_val, 0))

        client = mock.Mock()
        client.count.side_effect = fake_count

        reason = sync._self_heal_reason(
            client, self.ROWS, changed=[], scope="/docs/a"
        )
        self.assertIn("empty", reason)
        _, kwargs = client.count.call_args
        self.assertIsNotNone(kwargs.get("count_filter"))
        self.assertEqual(kwargs["count_filter"].must[0].key, "root")
        self.assertEqual(kwargs["count_filter"].must[0].match.value, "/docs/a")


class SelfHealForceTest(unittest.TestCase):
    """An empty store must force a diff, even though nothing changed on disk."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_empty_store_forces_reindex(self):
        client = mock.Mock()
        client.count.return_value = mock.Mock(count=0)
        rows = {"a.md": {"status": "indexed", "chunk_count": 3}}
        meta = mock.Mock(rel_path="a.md", size=1, mtime_ns=1)
        calls: list[bool] = []

        def fake_diff(scope, files, version, force=False):
            calls.append(force)
            result = Diff()
            if force:
                result.modified.append("a.md")
            return result

        cache = mock.Mock()
        cache.rows.return_value = rows
        cache.diff.side_effect = fake_diff

        with mock.patch.object(sync, "get_client", lambda: client), \
             mock.patch.object(sync, "_ensure_collection", lambda *a, **k: False), \
             mock.patch.object(sync, "_classify_changes", lambda *a, **k: ({"a.md": "h"}, ["a.md"])), \
             mock.patch.object(sync, "index_paths_detailed", lambda *a, **k: ([], 0, {})), \
             mock.patch.object(sync, "_sync_outlines", lambda *a, **k: {"updated": 0}), \
             mock.patch.object(sync, "_prune_cache_after_heal", lambda *a, **k: None), \
             mock.patch("app.indexing.metadata.get_cache", lambda: cache), \
             mock.patch("app.indexing.scanner.snapshot", lambda root: {"a.md": meta}), \
             mock.patch.object(sync, "_resolve_root", lambda r: Path(r)):
            stats = sync.sync_folder(self.root, auto_prune=False)

        self.assertEqual(calls, [False, True])
        self.assertEqual(
            stats.get("self_healed"), "store is empty but cache expects 3 points"
        )


class SchemaChangeGuardTest(unittest.TestCase):
    """``_ensure_collection`` must never delete a populated store silently."""

    def _client(self, *, exists: bool, count: int) -> mock.Mock:
        client = mock.Mock()
        entry = mock.Mock()
        entry.name = "docs_local"
        client.get_collections.return_value = mock.Mock(
            collections=[entry] if exists else []
        )
        params = mock.Mock()
        params.vectors = {"dense": mock.Mock(size=1024)}
        params.sparse_vectors = {"bm25": mock.Mock()}
        client.get_collection.return_value = mock.Mock(
            config=mock.Mock(params=params)
        )
        client.count.return_value = mock.Mock(count=count)
        return client

    def test_populated_store_is_never_deleted(self):
        client = self._client(exists=True, count=3959)
        params = client.get_collection.return_value.config.params
        params.vectors = {"dense": mock.Mock(size=4096)}
        with mock.patch.object(qdrant_index, "EMBEDDING_DIM", 1024):
            with self.assertRaises(RuntimeError) as ctx:
                qdrant_index._ensure_collection(client)
        self.assertIn("Refusing to delete", str(ctx.exception))
        client.delete_collection.assert_not_called()

    def test_empty_store_is_recreated(self):
        client = self._client(exists=True, count=0)
        params = client.get_collection.return_value.config.params
        params.vectors = {"dense": mock.Mock(size=4096)}
        with mock.patch.object(qdrant_index, "EMBEDDING_DIM", 1024):
            self.assertTrue(qdrant_index._ensure_collection(client))


class InstanceLockTest(unittest.TestCase):
    """The lock file refuses a second holder until the first releases it."""

    def test_lock_file_blocks_second_holder(self):
        from filelock import FileLock, Timeout

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".instance.lock"
            first = FileLock(str(path), timeout=0)
            second = FileLock(str(path), timeout=0)
            first.acquire()
            try:
                with self.assertRaises(Timeout):
                    second.acquire()
            finally:
                first.release()
            second.acquire()
            second.release()

    def test_acquire_writes_pid_to_separate_marker_file(self):
        from filelock import FileLock
        from app.retrieval import store

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / ".instance.lock"
            pid_path = Path(tmp) / ".docintel.pid"
            with mock.patch.object(store, "_INSTANCE_LOCK_PATH", lock_path), \
                 mock.patch.object(store, "_PID_FILE", pid_path), \
                 mock.patch.object(store, "_instance_lock", None), \
                 mock.patch.object(store, "_lock_class_for", return_value=FileLock):
                store._acquire_instance_lock()
                try:
                    self.assertEqual(pid_path.read_text(encoding="utf-8").strip(), str(os.getpid()))
                    self.assertEqual(lock_path.read_text(encoding="utf-8"), "")
                    self.assertEqual(store._instance_holder(), os.getpid())
                finally:
                    store._release_instance_lock()
                self.assertFalse(pid_path.exists())

    def test_soft_lock_recovers_from_dead_pid_marker(self):
        from filelock import SoftFileLock
        from app.retrieval import store

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / ".instance.lock"
            pid_path = Path(tmp) / ".docintel.pid"
            lock_path.write_text("", encoding="utf-8")
            pid_path.write_text("999999", encoding="utf-8")
            with mock.patch.object(store, "_INSTANCE_LOCK_PATH", lock_path), \
                 mock.patch.object(store, "_PID_FILE", pid_path), \
                 mock.patch.object(store, "_instance_lock", None), \
                 mock.patch.object(store, "_lock_class_for", return_value=SoftFileLock), \
                 mock.patch.object(store, "_pid_alive", return_value=False):
                lock = store._acquire_instance_lock()
                try:
                    self.assertTrue(lock.is_locked)
                    self.assertEqual(store._instance_holder(), os.getpid())
                finally:
                    store._release_instance_lock()

    def test_lock_class_uses_soft_lock_on_wsl_drvfs(self):
        from filelock import FileLock, SoftFileLock
        from app.retrieval import store

        with mock.patch.object(store, "_is_wsl", return_value=True):
            self.assertIs(store._lock_class_for(Path("/mnt/f/llm/qdrant/.instance.lock")), SoftFileLock)
            self.assertIs(store._lock_class_for(Path("/home/user/qdrant/.instance.lock")), FileLock)
        with mock.patch.object(store, "_is_wsl", return_value=False):
            self.assertIs(store._lock_class_for(Path("/mnt/f/llm/qdrant/.instance.lock")), FileLock)


class EmbeddingCacheSchemaTest(unittest.TestCase):
    """Schema setup runs once in ``__init__``, not on every read/write."""

    def test_schema_initialized_once_in_init(self):
        from app.retrieval.embedding_cache_store import EmbeddingCache

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cache.sqlite3"
            cache = EmbeddingCache(db_path)
            with mock.patch.object(
                cache, "_ensure_schema", side_effect=AssertionError("must not re-run")
            ):
                self.assertEqual(cache.put_many([("hello", [1.0, 2.0])], "m1"), 1)
                self.assertEqual(cache.count("m1"), 1)
                got = cache.get_many(["hello"], "m1")
                self.assertEqual(got["hello"], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()