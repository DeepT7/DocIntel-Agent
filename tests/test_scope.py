"""Tests for scope resolution and normalization.

Run with::

    python -m unittest tests.test_scope -v

WSL/non-WSL branches are driven by patching ``scope._is_wsl`` (deterministic on any
host), not by faking ``platform.uname``. Case folding is driven by patching
``scope._is_case_insensitive_path`` so both branches are covered on every OS.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.core import scope


def _as_wsl():
    return mock.patch.object(scope, "_is_wsl", return_value=True)


def _as_posix_host():
    return mock.patch.object(scope, "_is_wsl", return_value=False)


class ResolveUserPathTest(unittest.TestCase):
    def test_windows_backslash_path_on_wsl(self):
        with _as_wsl(), mock.patch.object(scope, "_is_case_insensitive_path", return_value=False):
            self.assertEqual(
                scope.resolve_user_path(r"F:\LLM\DocIntel_Agent"),
                Path("/mnt/f/LLM/DocIntel_Agent"),
            )

    def test_windows_forward_slash_path_on_wsl(self):
        with _as_wsl(), mock.patch.object(scope, "_is_case_insensitive_path", return_value=False):
            self.assertEqual(
                scope.resolve_user_path("c:/Users/me/docs"),
                Path("/mnt/c/Users/me/docs"),
            )

    def test_quotes_are_stripped(self):
        with _as_wsl(), mock.patch.object(scope, "_is_case_insensitive_path", return_value=False):
            self.assertEqual(
                scope.resolve_user_path('"F:\\LLM\\Docs"'),
                Path("/mnt/f/LLM/Docs"),
            )

    def test_dotdot_is_resolved(self):
        with _as_posix_host(), tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            (base / "a" / "b").mkdir(parents=True)
            self.assertEqual(
                scope.resolve_user_path(str(base / "a" / "b" / "..")),
                (base / "a").resolve(),
            )

    def test_tilde_is_expanded(self):
        with _as_posix_host():
            resolved = scope.resolve_user_path("~")
            self.assertEqual(resolved, Path(os.path.expanduser("~")).resolve())
            self.assertNotIn("~", resolved.as_posix())


class NormalizeRootTest(unittest.TestCase):
    def test_case_insensitive_filesystem_folds_to_lower(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            with mock.patch.object(
                scope, "_is_case_insensitive_path", return_value=True
            ):
                self.assertEqual(scope.normalize_root(str(path)), path.as_posix().lower())

    def test_case_sensitive_filesystem_keeps_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            mixed = Path(tmp).resolve() / "MiXeD"
            mixed.mkdir()
            with mock.patch.object(
                scope, "_is_case_insensitive_path", return_value=False
            ):
                self.assertEqual(scope.normalize_root(str(mixed)), mixed.as_posix())


class CaseInsensitiveProbeTest(unittest.TestCase):
    def test_native_windows_and_macos_are_case_insensitive(self):
        with mock.patch.object(scope.sys, "platform", "win32"):
            self.assertTrue(scope._is_case_insensitive_path(Path("/anywhere")))
        with mock.patch.object(scope.sys, "platform", "darwin"):
            self.assertTrue(scope._is_case_insensitive_path(Path("/anywhere")))

    def test_missing_path_returns_false(self):
        with mock.patch.object(scope.sys, "platform", "linux"):
            self.assertFalse(
                scope._is_case_insensitive_path(Path("/no/such/path/anywhere"))
            )


class ListFilesTest(unittest.TestCase):
    def test_lazy_limit_and_supported_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "a.md").write_text("x")
            (root / "ignored.xyz").write_text("x")
            (root / "sub").mkdir()
            (root / "sub" / "b.pdf").write_text("x")
            with mock.patch.object(
                scope, "_is_case_insensitive_path", return_value=False
            ):
                files = scope.list_files(str(root), limit=10)
            self.assertIn("a.md", files)
            self.assertIn("sub/b.pdf", files)
            self.assertNotIn("ignored.xyz", files)

            with mock.patch.object(
                scope, "_is_case_insensitive_path", return_value=False
            ):
                limited = scope.list_files(str(root), limit=1)
            self.assertEqual(len(limited), 1)
