"""Helpers for the folder scope stored as the ``root`` payload field."""

import os
import platform
import re
import sys
from pathlib import Path

from app.core.config import SUPPORTED_EXTENSIONS, WORKSPACE_MAX_FILES

_WINDOWS_DRIVE_RE = re.compile(r"^([a-zA-Z]):[\\/](.*)")


def _is_wsl() -> bool:
    """True when running under Windows Subsystem for Linux."""
    return "microsoft" in platform.uname().release.lower()


def _existing_anchor(path: Path) -> Path | None:
    """The given path if it exists, else its nearest existing ancestor."""
    current = path
    while True:
        try:
            if current.exists():
                return current
        except OSError:
            return None
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _is_case_insensitive_path(path: Path) -> bool:
    """Whether the filesystem holding ``path`` ignores letter case.

    Windows/macOS are case-insensitive; elsewhere this probes the nearest existing
    named component by swapping its case and checking ``os.path.samefile``.
    """
    if sys.platform in ("win32", "darwin"):
        return True

    anchor = _existing_anchor(path)
    if anchor is None:
        return False

    current = anchor
    while True:
        if any(ch.isalpha() for ch in current.name):
            candidate = current.with_name(current.name.swapcase())
            if candidate != current:
                try:
                    if candidate.exists() and os.path.samefile(current, candidate):
                        return True
                except OSError:
                    pass
            # Named component exists but its case variant does not: case-sensitive.
            return False
        parent = current.parent
        if parent == current:
            return False
        current = parent


def resolve_user_path(raw_path: str | Path) -> Path:
    """Return the absolute path the user typed.

    On WSL a Windows drive path (``F:\\LLM\\DocIntel``) is rewritten to
    ``/mnt/<drive>/<rest>`` first.
    """
    path_str = str(raw_path).strip().strip('"').strip("'")

    if _is_wsl():
        match = _WINDOWS_DRIVE_RE.match(path_str)
        if match:
            drive = match.group(1).lower()
            rest = match.group(2).replace("\\", "/")
            return Path(f"/mnt/{drive}/{rest}").expanduser().resolve()

    return Path(path_str).expanduser().resolve()


def validate_folder(raw: str | Path) -> Path:
    """Resolve the folder and check that it is a directory we can read."""
    path = resolve_user_path(raw)
    if not path.exists():
        raise ValueError(
            f"Folder not found: {str(raw).strip()} (resolved to {path.as_posix()})"
        )
    if not path.is_dir():
        raise ValueError(f"Not a folder: {path.as_posix()}")
    return path


def normalize_root(root: str | Path) -> str:
    """Canonical string used as the ``root`` payload and query scope.

    Lower-cased on case-insensitive filesystems so ``LLM`` and ``llm`` share one
    scope; case is kept on case-sensitive filesystems.
    """
    resolved = resolve_user_path(root)
    rendered = resolved.as_posix()
    if _is_case_insensitive_path(resolved):
        return rendered.lower()
    return rendered


def list_files(scope: str, limit: int = WORKSPACE_MAX_FILES) -> list[str]:
    """Relative paths of supported files under ``scope``, sorted, bounded by ``limit``."""
    if not scope:
        return []
    root = Path(normalize_root(scope))
    try:
        if not root.exists():
            return []
    except OSError:
        return []

    files: list[str] = []

    def walk(directory: Path) -> bool:
        """Collect files under ``directory``; return True when ``limit`` is hit."""
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            return False
        for entry in entries:
            try:
                if entry.is_dir():
                    if walk(entry):
                        return True
                elif entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(entry.relative_to(root).as_posix())
                    if len(files) >= limit:
                        return True
            except OSError:
                continue
        return False

    walk(root)
    return files
