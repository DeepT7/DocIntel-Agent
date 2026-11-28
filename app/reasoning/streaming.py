"""Server-Sent Events plumbing for the answer turn.

The answer work happens inside synchronous nodes (retrieval, the bounded tool
loop, final generation), but the browser must see progress *while* that work
runs. Two protocols are used, each where it fits:

* ``emit(event, data)`` — a plain callback. ``run_rag`` / ``ask`` take it as an
  optional argument and use it for library-level events (routing, retrieval).
* ``status(message, **data)`` — an object installed in a ``contextvars`` slot
  for the duration of one turn, so ``answer_node`` can publish per-tool progress
  without a new parameter on every node signature.

``SSEEmitter`` implements *both*: it is thread-safe (nodes run in a worker
thread), formats each frame as ``event: ...\ndata: ...\n\n`` into a bounded
queue, and is iterated by the endpoint. ``RecordingEmitter`` is the test stand-in
and collects events as plain dicts. ``emit_status`` is a no-op when no emitter
is installed, so the CLI and every non-streaming caller behave as before.
"""

from __future__ import annotations

import json
import queue
import threading
from contextvars import ContextVar
from typing import Callable, Iterator

_CURRENT: ContextVar[object | None] = ContextVar("docintel_emitter", default=None)

# How long a stream waits for the next event before writing a heartbeat comment.
# A comment keeps proxies from closing an idle connection and lets the server
# notice a browser that went away (``write`` then fails).
_HEARTBEAT_SECONDS = 15.0

# Upper bound on queued frames: a browser that stopped reading must not let the
# answer thread grow the queue without limit.
_MAX_QUEUED = 256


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
            # Dropping a progress frame is harmless; the final ``done`` still
            # matters, so it is allowed to block briefly instead of vanishing.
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
    """The ``status`` protocol over a plain callback, keeping a copy in memory.

    Used to bridge a library-level ``emit(event, data)`` callback into the
    context-var status slot, and as the test stand-in (inspect ``events``).
    """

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
    """Run ``body`` in a worker thread and stream its public events.

    ``body`` receives an ``emit(event, data)`` callback and returns nothing; its
    return value is discarded, exactly like SSE clients expect (the final state
    arrives in the ``done`` event). Exceptions inside ``body`` become an
    ``error`` event followed by ``done``, so the browser never hangs.
    """
    emitter = SSEEmitter()

    def emit(event: str, data: dict) -> None:
        emitter.emit(event, data)

    def run() -> None:
        try:
            body(emit)
        except Exception as error:  # noqa: BLE001 - reported to the client
            print(f"ask_stream: {type(error).__name__}: {error}")
            emitter.emit("error", {"message": str(error) or type(error).__name__})
        finally:
            emitter.close()

    threading.Thread(target=run, name="ask-stream", daemon=True).start()
    yield from emitter
