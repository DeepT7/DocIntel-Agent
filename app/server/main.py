"""HTTP surface for the whole system (API-first).

Every capability is reachable over HTTP, and the UI is
only a client. This lets the Main window be an ordinary browser page while the
same API can later serve a TypeScript frontend.

Run:  uvicorn app.server.main:app --reload --port 8756
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import app_state, jobs
from app.core.config import PRIMARY_DOCS_MAX
from app.core.scope import validate_folder
from app.indexing.manager import get_manager
from app.reasoning.streaming import stream_events
from app.capabilities.ask import (
    answer_without_context as cap_answer_without_context,
    ask as cap_ask,
)
from app.capabilities.outline import outline as cap_outline, section as cap_section
from app.capabilities.registry import (
    build_missing as cap_build_cards,
    get_card as cap_get_card,
    list_cards as cap_list_cards,
)
from app.capabilities.router import (
    VALID_SCOPE_MODES,
    resolve_scope as cap_resolve_scope,
    route as cap_route,
)
from app.capabilities.sources import list_sources as cap_sources
from app.capabilities.sync import sync as cap_sync
from app.server.folder_picker import pick_folder as pick_folder_path


def _queue_cards(scope: str) -> None:
    """Build missing/stale document cards in the background (deduplicated)."""
    name = f"cards:{scope}"
    for job in jobs.list_jobs():
        if job["name"] == name and job["status"] in ("queued", "running"):
            return
    jobs.submit(name, cap_build_cards, scope, force=False)


def _sync_scope(scope: str) -> dict:
    """Index changed files, keep real-time updates on, and refresh cards."""
    stats = cap_sync(scope)
    get_manager().ensure_watcher(scope)
    _queue_cards(scope)
    return stats


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start the background indexer/watcher for the remembered folder."""
    manager = get_manager()
    # Drop stale scopes (TTL) and orphaned derived files before serving.
    try:
        from app.indexing.maintenance import run_auto_prune

        stats = run_auto_prune()
        if stats.get("pruned") or stats.get("orphans"):
            print(f"maintenance: {stats}")
    except Exception as error:
        print(f"warning: maintenance failed: {error}")
    scope = app_state.get_scope()
    if scope:
        try:
            manager.start(scope)
        except Exception as error:  # a bad saved folder must not block the API
            print(f"warning: could not start file watcher: {error}")
        # Catch up on edits made while the server was down. The watcher starts
        # first so edits made during the scan are not lost.
        jobs.submit(f"sync:{scope}", _sync_scope, scope)
    try:
        yield
    finally:
        manager.shutdown()


app = FastAPI(title="DocIntel", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class ScopeRequest(BaseModel):
    path: str
    conversation_id: Optional[str] = None


class SyncRequest(BaseModel):
    scope: Optional[str] = None


class AskRequest(BaseModel):
    query: str
    scope: Optional[str] = None
    conversation_id: Optional[str] = None
    path: Optional[str] = None  # restrict the answer to one document
    paths: Optional[list[str]] = None  # restrict to several documents (cross-paper)
    # Open notes supplied by the UI. Used only in No-Context / Notes Only mode
    # (every source switched off); ignored when documents are being searched.
    notes: Optional[list[str]] = None
    top_k: Optional[int] = None
    history: Optional[list[dict]] = None
    use_session: bool = True
    # Explicit switch: apply the sidebar source selection (server-side truth).
    # Distinguishes "no filter" from "the user unchecked everything".
    use_selection: bool = False
    allow_external: bool = False
    # Thinking mode: let the answer model reason before answering (slower and
    # more expensive, but better on multi-step questions).
    thinking: bool = False
    save: bool = True


class WorkingSetRequest(BaseModel):
    paths: list[str] = []
    conversation_id: Optional[str] = None


class ClearRequest(BaseModel):
    conversation_id: Optional[str] = None


class SelectionRequest(BaseModel):
    paths: list[str] = []  # documents to EXCLUDE from the query scope


class RegistryRequest(BaseModel):
    scope: Optional[str] = None
    force: bool = False


class PrefsRequest(BaseModel):
    # Days without use after which a folder is auto-cleaned; 0 disables it.
    auto_clean_days: Optional[int] = None


def _resolve_scope(scope: Optional[str]) -> str | None:
    return scope or app_state.get_scope()


# Document scoping (which files a message is about) now lives in
# app.capabilities.router: one LLM turn-router replaces the old title matcher.


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/pick-folder")
def pick_folder() -> dict:
    """Open the OS-native folder dialog on the machine running the server."""
    try:
        return {"path": pick_folder_path()}
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))


@app.get("/api/state")
def state(conversation_id: str = app_state.DEFAULT_CONVERSATION) -> dict:
    return app_state.snapshot(conversation_id)


@app.post("/api/scope")
def set_scope(request: ScopeRequest) -> dict:
    # Use the folder exactly as the user typed it, but check that it is a real
    # directory first (a mistyped path must not create a stray folder).
    try:
        path = validate_folder(request.path)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    conv_id = request.conversation_id or app_state.DEFAULT_CONVERSATION
    app_state.set_scope(path.as_posix(), conv_id)
    # Mechanism 3: start watching the new folder (previous watcher is stopped).
    try:
        get_manager().start(path.as_posix())
    except Exception as error:
        print(f"warning: could not start file watcher: {error}")
    return app_state.snapshot(conv_id)


@app.post("/api/sync")
def sync(request: SyncRequest) -> dict:
    """Queue an incremental re-index; poll ``/api/job/{id}`` for the result."""
    scope = _resolve_scope(request.scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")

    name = f"sync:{scope}"
    for job in jobs.list_jobs():
        if job["name"] == name and job["status"] in ("queued", "running"):
            return {"job_id": job["id"], "deduplicated": True}

    return {"job_id": jobs.submit(name, _sync_scope, scope)}


@app.get("/api/tree")
def tree(scope: Optional[str] = None) -> dict:
    """Mechanism 1: folder structure + file metadata, without reading contents."""
    scope = _resolve_scope(scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")
    try:
        return get_manager().tree(scope)
    except (FileNotFoundError, OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/file")
def file_content(
    scope: Optional[str] = None,
    path: str = "",
    max_bytes: Optional[int] = None,
) -> dict:
    """Mechanism 4: read one raw file from disk on demand."""
    scope = _resolve_scope(scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")
    try:
        return get_manager().read(scope, path, max_bytes)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/index/status")
def index_status(scope: Optional[str] = None) -> dict:
    """Watcher mode, queue depth and file-state counters."""
    return get_manager().status(_resolve_scope(scope))


@app.get("/api/index/failures")
def index_failures(scope: Optional[str] = None) -> list[dict]:
    """Files whose last indexing attempt failed, with the reason (for the UI)."""
    from app.indexing.metadata import get_cache

    target = _resolve_scope(scope)
    if not target:
        return []
    return get_cache().failed(target)


@app.post("/api/prune")
def prune(scope: Optional[str] = None, orphans: bool = False) -> dict:
    """Manually drop one folder's index, or clean orphaned registry/insights."""
    from app.indexing.maintenance import prune_orphans, prune_scope

    if orphans:
        return prune_orphans()
    target = _resolve_scope(scope)
    if not target:
        raise HTTPException(status_code=400, detail="no scope selected")
    return {"scope": target, **prune_scope(target)}


def _effective_ttl_days() -> int:
    """User setting when set to a positive value, else the config default."""
    from app.core.config import SCOPE_TTL_DAYS

    stored = app_state.get_settings().get("auto_clean_days")
    if isinstance(stored, int) and stored > 0:
        return stored
    return int(SCOPE_TTL_DAYS or 0)


@app.get("/api/settings")
def get_settings() -> dict:
    """Cleanup preferences plus the folders currently held in the index."""
    from app.indexing.maintenance import _scope_last_used
    from app.indexing.metadata import get_cache

    cache = get_cache()
    folders = []
    for scope in cache.scopes():
        state = cache.scope_state(scope) or {}
        folders.append(
            {
                "scope": scope,
                "files": len(cache.rows(scope)),
                "last_used": _scope_last_used(state, list(cache.rows(scope).values())),
            }
        )
    folders.sort(key=lambda f: f["last_used"], reverse=True)
    return {
        "auto_clean_days": app_state.get_settings().get("auto_clean_days", 0),
        "ttl_days": _effective_ttl_days(),
        "folders": folders,
    }


@app.post("/api/settings")
def update_settings(request: PrefsRequest) -> dict:
    values = {}
    if request.auto_clean_days is not None:
        if request.auto_clean_days < 0:
            raise HTTPException(status_code=400, detail="days must be >= 0")
        values["auto_clean_days"] = int(request.auto_clean_days)
    app_state.set_settings(values)
    return get_settings()


@app.get("/api/sources")
def sources(scope: Optional[str] = None) -> list[dict]:
    scope = _resolve_scope(scope)
    return cap_sources(scope) if scope else []


@app.get("/api/outline")
def outline(scope: Optional[str] = None, path: str = "") -> dict:
    """The canonical section tree (table of contents) of one document."""
    scope = _resolve_scope(scope)
    if not scope or not path:
        raise HTTPException(status_code=400, detail="scope and path are required")
    return cap_outline(scope, path)


@app.get("/api/section")
def section(
    scope: Optional[str] = None, path: str = "", section_id: str = ""
) -> list[dict]:
    """Read one or more whole sections by canonical id (comma-separated).

    A parent id (``s4``) includes its subtree; a child id (``s4.1``) includes
    that branch, including its table chunks.
    """
    scope = _resolve_scope(scope)
    section_ids = [item.strip() for item in section_id.split(",") if item.strip()]
    if not scope or not path or not section_ids:
        raise HTTPException(
            status_code=400, detail="scope, path and section_id are required"
        )
    return cap_section(scope, path, section_ids)


# --------------------------------------------------------------------------- #
# Q&A over the folder (LangGraph RAG, scoped, multi-turn)
# --------------------------------------------------------------------------- #
@dataclass
class TurnPlan:
    """Everything one /api/ask turn needs, decided in exactly one place.

    All precedence rules live in ``decide_turn``; ``ask`` only executes the
    plan, so scope handling can never drift between two guardrails.
    """

    history: list[dict]        # messages used for this turn
    no_context: bool           # No-Context / Notes Only mode
    requested: list[str]       # explicit path(s) from the request
    routed_docs: list[str]     # documents the router picked (for mentions)
    last_used: list[str]       # exact scope of the previous turn
    source_files: list[str]    # every file in the folder (no-context branch)
    intent: str
    mode: str                  # scope_mode, normalized
    target: list[str] | None   # final scope; None = whole folder
    queries: list[str]         # per-document queries, aligned with target
    mentions: list[str]        # documents named this turn (working-set chips)


def decide_turn(request: AskRequest, scope: str, conv_id: str) -> TurnPlan:
    """Decide the whole turn — history, intent, scope, queries — in ONE function.

    Document scope for this turn. One LLM turn-router (Level 3) decides both
    the intent and which files the message is about, by content (Document
    Cards), not by matching file names. Precedence (highest first):

        explicit path(s) in the request -> exactly those
        sidebar source selection (L1)   -> the checked files
        router target_doc_ids           -> those documents
        inherit previous turn           -> last_used (guardrail)
        otherwise                       -> None: search the whole folder
    """
    history = request.history
    if history is None and request.use_session:
        history = app_state.get_session(conv_id)
    else:
        history = history or []

    requested = list(dict.fromkeys(
        [*(request.paths or []), *([request.path] if request.path else [])]
    ))
    sources = cap_sources(scope) if (request.use_session or request.use_selection) else []
    source_paths = {s["path"] for s in sources if s.get("path")}
    # Exact scope of the previous turn, minus files that no longer exist.
    last_used = [
        path for path in app_state.get_last_used_docs(conv_id) if path in source_paths
    ]

    # Explicit source selection (UI toggles). `use_selection` is an explicit
    # signal, so "everything unchecked" is a real state: switch to No-Context /
    # Notes Only instead of silently searching the excluded files.
    selected: list[str] | None = None
    no_context = False
    if request.use_selection:
        excluded = set(app_state.get_excluded_docs())
        if excluded:
            selected = [
                s["path"] for s in sources
                if s.get("path") and s["path"] not in excluded
            ]
            # Explicit request paths still win, so only enter No-Context when
            # none were given.
            no_context = not selected and not requested

    if no_context:
        # No document cards and no router: the no-context prompt handles chat,
        # workspace metadata, notes and general knowledge in one turn.
        return TurnPlan(
            history=history, no_context=True, requested=requested, routed_docs=[],
            last_used=last_used,
            source_files=[s.get("path") for s in sources if s.get("path")],
            intent="no_context", mode="", target=None, queries=[], mentions=[],
        )

    if request.use_session:
        # The previous scope is passed explicitly; the model no longer has to
        # rediscover it from the last four messages.
        routed = cap_route(scope, request.query, history, current_docs=last_used)
    else:
        routed = {"intent": "question", "scope_mode": "", "doc_paths": [], "queries": []}

    intent = routed.get("intent", "question")
    routed_docs = list(routed.get("doc_paths") or [])
    routed_queries = list(routed.get("queries") or [])
    mode = str(routed.get("scope_mode") or "").strip().upper()
    if mode not in VALID_SCOPE_MODES:
        mode = ""  # _resolve_target applies the deterministic fallback

    target, mode = _resolve_target(
        requested, selected, intent, mode, routed_docs, last_used
    )
    queries = _align_queries(target, routed_docs, routed_queries)

    # Documents "named" this turn, for the working-set chips: explicit request
    # paths, the router's picks, or an inherited previous scope.
    inherited = (target or []) if (
        mode == "INHERIT_PREVIOUS"
        or (intent == "followup" and not routed_docs and target and target == last_used)
    ) else []
    mentions = requested or routed_docs or inherited

    return TurnPlan(
        history=history, no_context=False, requested=requested,
        routed_docs=routed_docs, last_used=last_used,
        source_files=[s.get("path") for s in sources if s.get("path")],
        intent=intent, mode=mode, target=target, queries=queries,
        mentions=mentions,
    )


def _resolve_target(
    requested: list[str],
    selected: list[str] | None,
    intent: str,
    mode: str,
    routed_docs: list[str],
    last_used: list[str],
) -> tuple[list[str] | None, str]:
    """Final document scope + normalized mode — the single precedence ladder."""
    if requested:
        return requested, "EXPLICIT_DOCS"
    if selected is not None:
        return selected, "EXPLICIT_DOCS"
    target = cap_resolve_scope(intent, mode, routed_docs, last_used)
    if mode == "INHERIT_PREVIOUS" and not target:
        return target, "GLOBAL_FOLDER"  # nothing to inherit on the first turn
    if not mode:
        # Normalise a missing/invalid router mode to the effective one.
        if target and intent == "followup" and target == last_used:
            return target, "INHERIT_PREVIOUS"
        if target:
            return target, "EXPLICIT_DOCS"
        return target, "GLOBAL_FOLDER"
    return target, mode


def _align_queries(
    target: list[str] | None,
    routed_docs: list[str],
    routed_queries: list[str],
) -> list[str]:
    """Keep the router's per-side queries aligned with the final document order.

    The router sees target_doc_ids in its own order; an explicit request or the
    sidebar selection may present the same documents in a different order.
    """
    if (
        target
        and routed_docs
        and len(target) == len(routed_docs)
        and set(target) == set(routed_docs)
        and len(routed_queries) == len(routed_docs)
    ):
        query_by_doc = dict(zip(routed_docs, routed_queries))
        return [query_by_doc[path] for path in target]
    return routed_queries


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    scope = _resolve_scope(request.scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")
    conv_id = request.conversation_id or app_state.DEFAULT_CONVERSATION

    plan = decide_turn(request, scope, conv_id)
    working = app_state.get_active_docs(conv_id)   # documents named so far (UI chips)
    if plan.mentions:
        app_state.set_active_docs([*working, *plan.mentions], conv_id)

    if plan.no_context:
        # No-Context / Notes Only: answer from history + open notes + file names +
        # general knowledge, and never touch the documents the user switched off.
        result = cap_answer_without_context(
            scope,
            request.query,
            chat_history=plan.history,
            notes=request.notes,
            files=plan.source_files,
            thinking=request.thinking,
        )
    else:
        result = cap_ask(
            scope,
            request.query,
            chat_history=plan.history,
            allow_external=request.allow_external,
            thinking=request.thinking,
            doc_paths=plan.target or None,
            top_k=request.top_k,
            intent=plan.intent,
            queries=plan.queries or None,
        )

    return _finish_turn(request, plan, result, conv_id)


@app.post("/api/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Same turn as ``/api/ask``, pushed as Server-Sent Events.

    Event contract (each ``data`` is JSON):

        ``status``  {"message": "...", "type": "status"}  progress while tools run
        ``done``    the full ``/api/ask`` response body
        ``error``   {"message": "..."}  a failed turn; ``done`` still follows

    Status lines reach the browser *during* retrieval and the tool loop
    ("Reading table ...", "Summarizing insight for document ..."), so the wait is
    explained before the answer arrives in ``done``. The browser gets a live
    progress line rather than a frozen spinner; the answer itself still arrives
    whole (tool loops cannot stream tokens without weakening the loop).
    """
    scope = _resolve_scope(request.scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")
    conv_id = request.conversation_id or app_state.DEFAULT_CONVERSATION

    def body(emit) -> None:
        try:
            plan = decide_turn(request, scope, conv_id)
        except Exception as error:  # noqa: BLE001 - surface as an SSE error
            print(f"ask_stream: routing failed ({error})")
            emit("error", {"message": str(error) or "routing failed"})
            return

        working = app_state.get_active_docs(conv_id)
        if plan.mentions:
            app_state.set_active_docs([*working, *plan.mentions], conv_id)

        if plan.no_context:
            result = cap_answer_without_context(
                scope,
                request.query,
                chat_history=plan.history,
                notes=request.notes,
                files=plan.source_files,
                thinking=request.thinking,
                emit=emit,
            )
        else:
            result = cap_ask(
                scope,
                request.query,
                chat_history=plan.history,
                allow_external=request.allow_external,
                thinking=request.thinking,
                doc_paths=plan.target or None,
                top_k=request.top_k,
                intent=plan.intent,
                queries=plan.queries or None,
                emit=emit,
            )

        emit("done", _finish_turn(request, plan, result, conv_id))

    return StreamingResponse(
        stream_events(body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Disable proxy buffering (nginx) so status lines arrive immediately.
            "X-Accel-Buffering": "no",
        },
    )


def _finish_turn(
    request: AskRequest, plan: TurnPlan, result: dict, conv_id: str
) -> dict:
    """Post-answer bookkeeping shared by ``/api/ask`` and ``/api/ask/stream``.

    Remembering the scope, learning the focus and saving the turn happen in one
    place, so the streaming endpoint cannot drift from the plain one.
    """
    # Remember the exact scope used this turn; the next follow-up inherits it.
    app_state.set_last_used_docs(plan.target or [], conv_id)

    # Learn the focus from what actually answered, so the next follow-up sticks.
    if plan.intent != "chat":
        answered = list(dict.fromkeys(
            s.get("path") for s in result.get("sources", []) if s.get("path")
        ))[:PRIMARY_DOCS_MAX]
        if answered:
            app_state.set_primary_docs(answered, conv_id)
        elif plan.target:
            app_state.set_primary_docs(plan.target, conv_id)

    if request.save:
        # One atomic write for the whole turn (question + answer).
        app_state.append_turns(
            conv_id,
            [("user", request.query), ("assistant", result.get("answer", ""))],
        )
    return {
        **result,
        "intent": result.get("intent", plan.intent),
        "scope_mode": plan.mode,
        "conversation_id": conv_id,
        "working_set": app_state.get_active_docs(conv_id),
        "primary_docs": app_state.get_primary_docs(conv_id),
        "routed_queries": plan.queries,
    }


@app.get("/api/session")
def session(conversation_id: str = app_state.DEFAULT_CONVERSATION) -> list[dict]:
    return app_state.get_session(conversation_id)


@app.post("/api/session/clear")
def session_clear(request: ClearRequest | None = None) -> dict:
    conv_id = (request.conversation_id if request else None) or app_state.DEFAULT_CONVERSATION
    app_state.clear_session(conv_id)
    return {"session": [], "conversation_id": conv_id}


@app.post("/api/conversation/new")
def conversation_new() -> dict:
    """Create an empty conversation and return its id."""
    return {"conversation_id": app_state.new_conversation()}


@app.get("/api/conversations")
def conversations() -> list[dict]:
    """Recent conversations (id, message count, last update)."""
    return app_state.list_conversations()


# --------------------------------------------------------------------------- #
# Working set: the documents (papers) the conversation is about
# --------------------------------------------------------------------------- #
@app.get("/api/working-set")
def get_working_set(conversation_id: str = app_state.DEFAULT_CONVERSATION) -> dict:
    return {
        "conversation_id": conversation_id,
        "active_docs": app_state.get_active_docs(conversation_id),
        "primary_docs": app_state.get_primary_docs(conversation_id),
    }


@app.post("/api/working-set")
def set_working_set(request: WorkingSetRequest) -> dict:
    """Replace the working set (used by the header to unpin a document)."""
    conv_id = request.conversation_id or app_state.DEFAULT_CONVERSATION
    active = list(dict.fromkeys(p for p in request.paths if p))
    app_state.set_active_docs(active, conv_id)
    # Drop any pinned document from the current focus if it was just unpinned.
    primary = [p for p in app_state.get_primary_docs(conv_id) if p in active]
    app_state.set_primary_docs(primary, conv_id)
    return {"conversation_id": conv_id, "active_docs": active, "primary_docs": primary}


# --------------------------------------------------------------------------- #
# Source selection: the documents the user unchecked in the sidebar list
# --------------------------------------------------------------------------- #
@app.get("/api/selection")
def get_selection() -> dict:
    return {"excluded_docs": app_state.get_excluded_docs()}


@app.post("/api/selection")
def set_selection(request: SelectionRequest) -> dict:
    return {"excluded_docs": app_state.set_excluded_docs(request.paths)}


# --------------------------------------------------------------------------- #
# Document Registry: a content-based "card" per file (Level 2)
# --------------------------------------------------------------------------- #
@app.get("/api/registry")
def registry(scope: Optional[str] = None) -> list[dict]:
    scope = _resolve_scope(scope)
    return cap_list_cards(scope) if scope else []


@app.get("/api/card")
def card(scope: Optional[str] = None, path: str = "") -> dict:
    scope = _resolve_scope(scope)
    if not scope or not path:
        raise HTTPException(status_code=400, detail="scope and path are required")
    found = cap_get_card(scope, path)
    if found is None:
        raise HTTPException(status_code=404, detail="no card for this file")
    return found


@app.post("/api/registry")
def build_registry(request: RegistryRequest) -> dict:
    """Build cards for every source that lacks a fresh one (background job)."""
    scope = _resolve_scope(request.scope)
    if not scope:
        raise HTTPException(status_code=400, detail="no scope selected")
    job_id = jobs.submit("registry", cap_build_cards, scope, request.force)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/job/{job_id}")
def job_status(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job id")
    return job


@app.get("/api/jobs")
def job_list() -> list[dict]:
    return jobs.list_jobs()


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    # Browsers request this automatically; answer 204 so it stops logging 404.
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8756)
