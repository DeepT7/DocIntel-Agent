"""SSE plumbing for the answer turn: callback + contextvar progress events, thread-safe queue."""

from __future__ import annotations

import json
import logging
import queue
import threading
from contextvars import ContextVar
from typing import Callable, Iterator

from app.core.config import STREAM_HEARTBEAT_SECONDS, STREAM_MAX_QUEUED

logger = logging.getLogger(__name__)

_CURRENT: ContextVar[object | None] = ContextVar("docintel_emitter", default=None)

# Heartbeat interval: keeps proxies from closing an idle connection.
_HEARTBEAT_SECONDS = STREAM_HEARTBEAT_SECONDS

# Upper bound on queued frames so a stalled reader cannot grow the queue without limit.
_MAX_QUEUED = STREAM_MAX_QUEUED


def install_emitter(emitter: "SSEEmitter | RecordingEmitter"):
    """Make ``emitter`` current for this context; return the reset token."""
    return _CURRENT.set(emitter)


def reset_emitter(token) -> None:
    _CURRENT.reset(token)


def emit_status(message: str, **data) -> None:
    """Publish one human-readable progress line (no-op without an emitter)."""
    emitter = _CURRENT.get()
    if emitter is None or not message:
        return
    emitter.status(message, **data)


def make_emitter(callback) -> "SSEEmitter | RecordingEmitter":
    """Wrap a plain ``emit(event, data)`` callback in the ``status`` protocol."""
    return RecordingEmitter(callback)


def sse_frame(event: str, data: dict) -> str:
    """One SSE frame. JSON is single-line, so no multi-line ``data:`` needed."""
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


class SSEEmitter:
    """Thread-safe event sink for one /api/ask/stream request."""

    def __init__(self) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=_MAX_QUEUED)

    def status(self, message: str, **data) -> None:
        self._put("status", {"message": message, **data})

    def emit(self, event: str, data: dict) -> None:
        self._put(event, data)

    def _put(self, event: str, data: dict) -> None:
        try:
            self._queue.put_nowait(sse_frame(event, data))
        except queue.Full:
            # Dropping a progress frame is harmless; ``done`` is allowed to block briefly.
            if event == "done":
                try:
                    self._queue.put(sse_frame(event, data), timeout=1.0)
                except queue.Full:
                    pass

    def close(self) -> None:
        """Signal the end of the stream (idempotent)."""
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def __iter__(self) -> Iterator[str]:
        while True:
            try:
                item = self._queue.get(timeout=_HEARTBEAT_SECONDS)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is None:
                return
            yield item


class RecordingEmitter:
    """The ``status`` protocol over a plain callback, keeping a copy in ``events``."""

    def __init__(self, callback=None) -> None:
        self.callback = callback
        self.events: list[dict] = []

    def status(self, message: str, **data) -> None:
        self.emit("status", {"message": message, **data})

    def emit(self, event: str, data: dict) -> None:
        self.events.append({"type": event, **data})
        if self.callback is not None:
            self.callback(event, data)


def stream_events(
    body: Callable[[Callable[[str, dict], None]], None],
) -> Iterator[str]:
    """Run ``body`` in a worker thread and stream its events; errors become ``error`` + ``done``."""
    emitter = SSEEmitter()

    def emit(event: str, data: dict) -> None:
        emitter.emit(event, data)

    def run() -> None:
        try:
            body(emit)
        except Exception as error:  # noqa: BLE001 - reported to the client
            logger.error("ask_stream: %s: %s", type(error).__name__, error)
            emitter.emit("error", {"message": str(error) or type(error).__name__})
        finally:
            emitter.close()

    threading.Thread(target=run, name="ask-stream", daemon=True).start()
    yield from emitter
