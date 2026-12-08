"""Shared Qdrant client: one embedded instance per process, with retry, owner pid, stale-lock recovery, and a lifetime filelock."""

import atexit
import os
import sys
import threading
import time
from pathlib import Path

from filelock import FileLock, Timeout
from qdrant_client import QdrantClient

from app.core.config import (
    QDRANT_COLLECTION,
    QDRANT_PATH,
    QDRANT_URL,
    STORE_OPEN_RETRIES,
    STORE_OPEN_RETRY_DELAY,
)

_client: QdrantClient | None = None

# Sync endpoints run in threads, so double-checked locking keeps client creation atomic.
_client_lock = threading.Lock()

# Marker written while THIS process holds the lock, so we can name the holder.
_PID_FILE = QDRANT_PATH / ".docintel.pid"

# Process-lifetime instance lock for embedded mode; holds the owner pid inside.
_INSTANCE_LOCK_PATH = QDRANT_PATH / ".instance.lock"
_instance_lock: FileLock | None = None


class EmbeddedStoreLocked(RuntimeError):
    """Another live process owns the embedded store; refuse to touch it."""

# Retry briefly so a reload/quick restart can release the lock first.
_OPEN_RETRIES = STORE_OPEN_RETRIES
_OPEN_RETRY_DELAY = STORE_OPEN_RETRY_DELAY


def _is_locked_error(error: BaseException) -> bool:
    return "already accessed by another instance" in str(error)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists but owned by someone else
        return True
    except OSError:
        return False
    return True


def _read_marker_pid() -> int | None:
    try:
        return int(_PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _lock_path() -> Path:
    return QDRANT_PATH / ".lock"


def _find_lock_holder() -> int | None:
    """Best-effort: the pid of the process holding ``.lock`` (Linux /proc scan)."""
    target = str(_lock_path().resolve())
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"{fd_dir}/{fd}") == target:
                    return int(entry)
            except OSError:
                continue
    return None


def _holder_pid() -> int | None:
    """Who currently holds the embedded lock, if we can tell."""
    marker = _read_marker_pid()
    if marker is not None and _pid_alive(marker):
        return marker
    return _find_lock_holder()


def _clear_stale_lock() -> None:
    """Remove the leftover lock + marker of a dead owner (only after confirming it is gone)."""
    for path in (_lock_path(), _PID_FILE):
        try:
            path.unlink()
        except OSError:
            pass


def _locked_message(last_error: BaseException | None) -> RuntimeError:
    holder = _holder_pid()
    if holder and holder == os.getpid():
        # Another thread in this process already opened it (misuse).
        detail = "already held by this process"
        hint = "use app.retrieval.store.get_client() instead of creating a client."
    elif holder:
        detail = f"(held by pid {holder})"
        hint = (
            "Embedded mode allows only one process at a time, so stop the other "
            f"process first — e.g. `kill {holder}` or "
            "`python -m app.retrieval.store --stop` — then retry."
        )
    else:
        detail = ""
        hint = (
            "Embedded mode allows only one process at a time; stop the other "
            "process and retry."
        )
    return RuntimeError(
        f"Embedded Qdrant at '{QDRANT_PATH}' is already open {detail}. {hint} "
        "For concurrent access set QDRANT_URL to a Qdrant server."
    )


def _open_embedded() -> QdrantClient:
    last_error: RuntimeError | None = None
    for attempt in range(_OPEN_RETRIES):
        try:
            return QdrantClient(path=str(QDRANT_PATH))
        except RuntimeError as error:
            if not _is_locked_error(error):
                raise
            last_error = error
            marker = _read_marker_pid()
            if marker is not None and not _pid_alive(marker):
                # Marker owner is gone: confirm no live holder before clearing the lock.
                if _find_lock_holder() is None:
                    _clear_stale_lock()
                    continue
            if attempt < _OPEN_RETRIES - 1:
                # No marker yet, or a live owner that may still be shutting down.
                time.sleep(_OPEN_RETRY_DELAY)
                continue
            break
    raise _locked_message(last_error) from last_error


def _instance_holder() -> int | None:
    """PID recorded inside ``.instance.lock`` by the process holding it."""
    try:
        return int(_INSTANCE_LOCK_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _acquire_instance_lock() -> FileLock:
    """Take the process-lifetime embedded lock, or fail fast (``timeout=0``) with a clear reason."""
    global _instance_lock
    if _instance_lock is not None and _instance_lock.is_locked:
        return _instance_lock

    _INSTANCE_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(_INSTANCE_LOCK_PATH), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        holder = _instance_holder()
        holder_note = f" (held by pid {holder})" if holder else ""
        hint = (
            f"Embedded Qdrant at '{QDRANT_PATH}' is already open in another "
            f"process{holder_note}. Only one process may use it at a time: stop "
            "that process (e.g. `python -m app.retrieval.store --stop`, or stop "
            "the API server) or point this run at its own store via "
            "DOCINTEL_STORE__QDRANT_PATH, then retry."
        )
        raise EmbeddedStoreLocked(hint) from error
    try:
        _INSTANCE_LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    _instance_lock = lock
    return lock


def _release_instance_lock() -> None:
    global _instance_lock
    lock = _instance_lock
    if lock is None:
        return
    _instance_lock = None
    try:
        if _instance_holder() == os.getpid():
            try:
                _INSTANCE_LOCK_PATH.write_text("", encoding="utf-8")
            except OSError:
                pass
        lock.release()
    except Exception:
        pass


def get_client() -> QdrantClient:
    global _client
    # Fast path: already created (no lock needed once the instance exists).
    if _client is not None:
        return _client

    with _client_lock:
        # Double-check: another thread may have created it while we waited.
        if _client is not None:
            return _client

        if QDRANT_URL:
            _client = QdrantClient(url=QDRANT_URL)
        else:
            # Take the lifetime lock before opening so a second process cannot reset the collection.
            _acquire_instance_lock()
            try:
                _client = _open_embedded()
            except BaseException:
                _release_instance_lock()
                raise
            _write_marker()

        atexit.register(_close)
        return _client


def _write_marker() -> None:
    try:
        _PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass


def _close() -> None:
    global _client
    with _client_lock:
        if _client is None:
            _release_instance_lock()
            return
        if not QDRANT_URL and _read_marker_pid() == os.getpid():
            try:
                _PID_FILE.unlink()
            except OSError:
                pass
        _client.close()
        _client = None
        _release_instance_lock()


def status() -> dict:
    """Diagnostic: whether the embedded store is locked and by whom."""
    holder = _holder_pid()
    instance_holder = _instance_holder()
    return {
        "mode": "server" if QDRANT_URL else "embedded",
        "url": QDRANT_URL or None,
        "path": str(QDRANT_PATH),
        "locked": holder is not None,
        "holder_pid": holder,
        "holder_alive": _pid_alive(holder) if holder else False,
        "instance_lock_held_by": instance_holder,
    }


if __name__ == "__main__":
    info = status()
    for key, value in info.items():
        print(f"{key}: {value}")
    if "--stop" in sys.argv[1:]:
        pid = info.get("holder_pid")
        if not pid or pid == os.getpid():
            print("nothing to stop")
        else:
            os.kill(pid, 15)
            print(f"sent SIGTERM to pid {pid}")
