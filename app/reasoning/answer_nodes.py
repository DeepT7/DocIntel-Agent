"""Answer-side nodes: source hydration, bounded tool loop, final generation."""

import json
from pathlib import Path

from app.core.config import (
    INDEX_DIR,
    MAX_TOKENS,
    SECTION_EXPAND_MAX_CHUNKS,
    SECTION_EXPAND_PER_SECTION,
    TABLE_TOOL_CONTEXT_CHARS,
    TABLE_TOOL_MAX_TABLES,
    TOOL_LOOP_MAX_ROUNDS,
    TOOL_RESULT_MAX_CHARS,
)
from app.core.models import RAGState
from app.core.prompts import build_answer_system, build_answer_user
from app.core.scope import list_files
from app.core.tracing import observe, update_current_span
from app.reasoning.answering import generate_answer
from app.reasoning.formatting import format_context
from app.reasoning.generation import _generate_with_tools
from app.reasoning.streaming import emit_status
from app.retrieval.retrieve import section_chunks
from app.tools import ToolContext
from app.tools.builtin.image_tools import hydrate_image_stubs
from app.tools.builtin.search_tools import tavily_search
from app.tools.builtin.table_tools import (
    available_tables,
    extract_table_references,
    hydrate_table_stubs,
    read_raw_table_tool,
    request_table_ids,
    table_chunk_from_raw,
)
from app.tools.registry import execute_tool, get_openai_tools


def _truncation_note(section_id: str, shown: int, total: int) -> str:
    """Marker that a section is only partly in the context."""
    return (
        f"[Section {section_id} partially shown: {shown} of {total} chunks. "
        f"Call read_section for this section to see the rest.]"
    )


def _expand_to_sections(
    chunks: list[dict],
    scope: str | None,
    per_section: int = SECTION_EXPAND_PER_SECTION,
    max_chunks: int = SECTION_EXPAND_MAX_CHUNKS,
) -> list[dict]:
    """Small-to-big: widen each retrieved chunk to its whole section.

    A clipped section carries a ``_truncation_note`` on its last chunk so the
    model knows it is incomplete.
    """
    expanded: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        if chunk_id and chunk_id in seen:
            continue
        if chunk_id:
            seen.add(chunk_id)
        expanded.append(chunk)
        if len(expanded) >= max_chunks:
            break

        path = chunk.get("path")
        section_id = chunk.get("section_id")
        if not path or not section_id:
            continue
        # One extra window tells us whether the section continues past the cap.
        siblings = section_chunks(
            scope,
            path,
            [section_id],
            limit=per_section + 2,
            include_descendants=False,
        )
        # ``siblings`` includes the retrieved chunk itself; count only the new
        # ones so the completeness check compares like with like.
        fresh = [s for s in siblings if s.get("chunk_id") not in seen]
        added = 0
        for sibling in fresh:
            sid = sibling.get("chunk_id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            expanded.append(sibling)
            added += 1
            if added >= per_section or len(expanded) >= max_chunks:
                break

        clipped = added < len(fresh) or len(expanded) >= max_chunks
        if clipped and section_id:
            shown = 1 + added
            total = shown + (len(fresh) - added)
            target = expanded[-1]
            note = _truncation_note(section_id, shown, total)
            base = str(target.get("text") or "").strip()
            target["text"] = f"{base}\n\n{note}" if base else note
            target["section_truncated"] = True

    return expanded[:max_chunks]


def _fetch_requested_tables(
    query: str,
    sources: list[dict],
    state: RAGState,
) -> list[dict]:
    """Bounded ``read_raw_table`` tool pass before answer generation.

    Runs only when the turn already involves tables, so ordinary prose questions
    pay no extra model call. The selector sees the Document Card table manifest
    and the current (possibly truncated) context.
    """
    scope = state.get("scope")
    if not scope:
        return sources
    paths = state.get("doc_paths") or list(
        dict.fromkeys(source.get("path") for source in sources if source.get("path"))
    )
    tables = available_tables(scope, paths or None)
    if not tables:
        return sources
    if not extract_table_references(query) and not any(
        source.get("chunk_type") == "table_stub" for source in sources
    ):
        return sources

    context = format_context(sources)[:TABLE_TOOL_CONTEXT_CHARS]
    selected = request_table_ids(
        query, context, tables, max_tables=TABLE_TOOL_MAX_TABLES
    )
    if not selected:
        return sources

    by_id = {table.get("table_id"): table for table in tables}
    existing = {
        source.get("asset_id") for source in sources if source.get("asset_id")
    }
    extra: list[dict] = []
    for table_id in selected:
        if table_id in existing:
            continue
        raw = read_raw_table_tool(table_id)
        if not raw:
            continue
        meta = by_id.get(table_id) or {}
        extra.append(
            table_chunk_from_raw(
                raw,
                table_number=meta.get("table_number")
                or raw.get("table_number")
                or "",
            )
        )
        existing.add(table_id)

    return [*sources, *extra] if extra else sources

def _external_sources(results: list[dict]) -> list[dict]:
    """Tavily results -> ExternalSource dicts (dedup by URL).

    ``external`` marks the entry so ``format_context`` can render a web result
    with its URL, and so the answer/UI can tell a web citation from a document
    chunk that happens to share a ``[Source N]`` number.
    """
    sources, seen = [], []
    for item in results:
        url = item.get("url") or ""
        if not url or url in seen:
            continue
        seen.append(url)
        sources.append({
            "title": item.get("title") or url,
            "url": url,
            "section_heading": "External Search",
            "score": 0.0,
            "breadcrumbs": [],
            "doc_type": "external_search",
            "external": True,
            "text": item.get("content") or "",
        })
    return sources


def _external_refs(results: list[dict]) -> list[dict]:
    """Tavily results -> compact ``{title, url, snippet}`` refs for the UI."""
    refs, seen = [], set()
    for item in results:
        url = item.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        refs.append({
            "title": item.get("title") or url,
            "url": url,
            "snippet": item.get("content") or "",
        })
    return refs


def _merge_external_refs(
    existing: list[dict], new: list[dict]
) -> list[dict]:
    """Union two ref lists, keeping the first entry per URL."""
    merged, seen = [], {ref.get("url") for ref in existing}
    merged.extend(existing)
    for ref in new:
        if ref.get("url") in seen:
            continue
        seen.add(ref.get("url"))
        merged.append(ref)
    return merged


def _web_refs_from_tool_output(output: str) -> list[dict]:
    """Parse the ``web_search`` tool's JSON output into ``{title, url, snippet}``."""
    try:
        payload = json.loads(output)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict) or not payload.get("ok"):
        return []
    return _external_refs(payload.get("results") or [])


def _proactive_web_fallback(query: str) -> tuple[list[dict], list[dict]]:
    """Search the web when retrieval returned nothing and web search is on.

    The LLM cannot be expected to call ``web_search`` on an empty context, so
    the answer node seeds the web results itself. Returns ``(sources, refs)``:
    context source dicts and the compact UI refs. Failures degrade to empty
    lists: the turn still answers honestly from the empty context.
    """
    outcome = tavily_search(query)
    if not outcome.get("ok"):
        return [], []
    results = outcome.get("results") or []
    return _external_sources(results), _external_refs(results)


def _sources_for_answer(state: RAGState) -> list[dict]:
    """Retrieved chunks -> section-expanded -> table/image-hydrated -> tool-expanded.

    Only images retrieval actually returned (source A) reach the context: their
    stubs already carry a real ``asset_id`` and caption. Images that were not
    retrieved are not listed here; the answer model can call ``list_images`` to
    discover them on demand (no per-turn prompt cost), then ``inspect_image``.
    """
    query = state.get("standalone_query") or state["query"]
    chunks = state.get("retrieved_chunks", [])
    sources = _expand_to_sections(chunks, state.get("scope"))
    sources = hydrate_table_stubs(sources)
    sources = hydrate_image_stubs(sources)
    return _fetch_requested_tables(query, sources, state)


def _tool_context(state: RAGState) -> ToolContext:
    """Build the hidden server-side context for tool calls in this turn."""
    return ToolContext(
        index_dir=Path(INDEX_DIR),
        scope_dir=state.get("scope"),
        extra={"doc_paths": list(state.get("doc_paths") or [])},
    )


def _answer_tools(state: RAGState) -> list[dict]:
    """Advertised tools for this turn; drop ``web_search`` when external is off."""
    tools = get_openai_tools()
    if not state.get("allow_external", False):
        tools = [
            tool for tool in tools
            if (tool.get("function") or {}).get("name") != "web_search"
        ]
    return tools





def _append_tool_result(context: str, tool_name: str, result: str) -> str:
    """Append a bounded tool result to the answer context."""
    block = f"[Tool result: {tool_name}]\n{result[:TOOL_RESULT_MAX_CHARS]}"
    return f"{context}\n\n{block}" if context else block


def _tool_call_args(raw_args: str) -> dict:
    """Best-effort argument parse for the progress line (never raises)."""
    try:
        parsed = json.loads(raw_args or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _describe_tool_call(name: str, raw_args: str) -> str:
    """One user-facing Vietnamese progress line for a tool the model called.

    Prose only: it names the object being read (a table caption, a document, a
    section) so the wait feels explained, without leaking chunk ids or paths.
    """
    args = _tool_call_args(raw_args)
    if name == "read_raw_table":
        table = str(args.get("asset_id") or "").strip()
        return (
            f"Reading table {table}…" if table else "Reading table…"
        )
    if name == "get_document_insight":
        path = str(args.get("path") or "").strip()
        if path:
            return f"Summarizing insight for document {Path(path).name}…"
        return "Summarizing document insight…"
    if name == "read_section":
        section = str(args.get("section") or "").strip()
        return (
            f"Reading section {section}…" if section else "Reading section content…"
        )
    if name == "list_sections":
        return "Listing document sections…"
    if name == "web_search":
        text = str(args.get("query") or "").strip()
        return (
            f'Searching the web for: "{text}"…' if text else "Searching the web…"
        )
    if name in ("inspect_image", "list_images", "view_image"):
        return "Viewing images in the document…"
    return "Running a lookup tool…"


def _available_documents(state: RAGState) -> list[str]:
    """File names in the folder, for the ``<available_documents>`` block.

    Metadata only: it lets the model answer "how many files" / "list the files"
    and name a document it wants more of, without implying their content was
    read. Read from the filesystem (the same source the no-context branch uses),
    so it never depends on cards having been built.
    """
    scope = state.get("scope")
    if not scope:
        return []
    try:
        return list_files(scope)
    except OSError as error:
        print(f"answer_node: document manifest unavailable ({error})")
        return []


@observe("answer_node", capture_output=False)
def answer_node(state: RAGState) -> dict:
    """Answer from hydrated sources, with a bounded tool-calling loop.

    Auto-hydration runs first (``_sources_for_answer``): small tables are inlined
    so the model can answer in one pass with zero tool calls. Only when the
    context still lacks cells — a table over ``TABLE_MAX_ROWS`` or a table that
    was not retrieved — does the LLM call ``read_raw_table``. At most
    ``TOOL_LOOP_MAX_ROUNDS`` rounds run; results are appended to the context and
    the model is asked again. Providers that reject tool use, or that return
    malformed arguments, fall back to plain text generation.
    """
    query = state.get("standalone_query") or state["query"]
    emit_status("Preparing context from the documents…")
    sources = _sources_for_answer(state)
    external_sources: list[dict] = []
    proactive_web_used = False
    if not state.get("retrieved_chunks") and state.get("allow_external", False):
        emit_status("No local context found, searching the web…")
        web_sources, external_sources = _proactive_web_fallback(query)
        proactive_web_used = True
        sources = [*sources, *web_sources]
    context = format_context(sources)
    available_documents = _available_documents(state)
    thinking = state.get("thinking", False)

    answer = ""
    tool_calls_used = 0
    fallback = ""
    if TOOL_LOOP_MAX_ROUNDS > 0:
        tools = _answer_tools(state)
        if tools:
            ctx = _tool_context(state)
            # Static rules in ``system`` (stable prefix across turns), data in
            # ``user``. Tool-loop appends only to the tail, so the prefix stays
            # byte-identical for the provider's prefix cache.
            messages: list[dict] = [
                {"role": "system", "content": build_answer_system(with_tools=True)},
                {"role": "user", "content": build_answer_user(query, context, available_documents)},
            ]
            for _round in range(TOOL_LOOP_MAX_ROUNDS):
                result = _generate_with_tools(
                    messages, tools, max_tokens=MAX_TOKENS["answer"], thinking=thinking
                )
                if not result.get("ok"):
                    # Provider lacks tool support or returned unusable JSON.
                    fallback = str(result.get("error") or "tool use unavailable")
                    print(f"answer_node: tool loop fallback ({fallback})")
                    break
                calls = result.get("tool_calls") or []
                if not calls:
                    emit_status("Composing the answer…")
                    answer = str(result.get("content") or "").strip()
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": str(result.get("content") or ""),
                        "tool_calls": calls,
                    }
                )
                for call in calls:
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    emit_status(_describe_tool_call(name, raw_args))
                    output = execute_tool(name, raw_args, ctx)
                    tool_calls_used += 1
                    if name == "web_search":
                        # Surface web citations to the UI even though the LLM
                        # only sees the Markdown tool message.
                        web_refs = _web_refs_from_tool_output(output)
                        external_sources = _merge_external_refs(
                            external_sources, web_refs
                        )
                    context = _append_tool_result(context, name, output)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id") or "",
                            "content": output,
                        }
                    )
            if not answer and not fallback:
                # Rounds exhausted with pending tool calls: force a final answer.
                emit_status("Composing the answer…")
                final = _generate_with_tools(
                    messages,
                    tools,
                    max_tokens=MAX_TOKENS["answer"],
                    thinking=thinking,
                    tool_choice="none",
                )
                if final.get("ok"):
                    answer = str(final.get("content") or "").strip()
                else:
                    fallback = str(final.get("error") or "tool use unavailable")

    if not answer:
        # Zero-tool path: no tools advertised, disabled, or the provider failed.
        # It carries the same manifest, so a fallback turn can still list files.
        emit_status("Drafting the answer from the context…")
        answer = generate_answer(
            query,
            context,
            thinking=thinking,
            available_documents=available_documents,
        )
    update_current_span(
        output=answer,
        num_sources=len(sources),
        answer_chars=len(answer),
        tool_calls=tool_calls_used,
        tool_fallback=fallback or None,
        external_fallback=proactive_web_used,
        available_documents=len(available_documents),
    )

    return {
        "context": context,
        "answer": answer,
        "sources": sources,
        "external_sources": external_sources,
    }
