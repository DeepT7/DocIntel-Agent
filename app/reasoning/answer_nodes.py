"""Answer-side nodes: source hydration, bounded tool loop, final generation."""

import json
import logging
from pathlib import Path

from app.core.config import (
    INDEX_DIR,
    MAX_TOKENS,
    SECTION_EXPAND_MAX_CHUNKS,
    SECTION_EXPAND_PER_SECTION,
    TOOL_LOOP_MAX_ROUNDS,
    TOOL_RESULT_MAX_CHARS,
)
from app.core.models import RAGState
from app.core.prompts import build_answer_prompt, build_answer_system, build_answer_user
from app.core.scope import list_files
from app.core.tracing import observe, update_current_span
from app.reasoning.formatting import format_context
from app.reasoning.generation import (
    ToolLoopStats,
    _generate,
    _generate_with_tools,
    _text_tool_call,
)
from app.reasoning.streaming import emit_status
from app.retrieval.retrieve import section_chunks
from app.tools import ToolContext
from app.tools.builtin.image_tools import hydrate_image_stubs
from app.tools.builtin.search_tools import tavily_search
from app.tools.builtin.table_tools import hydrate_table_stubs
from app.tools.registry import execute_tool, get_openai_tools

logger = logging.getLogger(__name__)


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
    """Widen each retrieved chunk to its section; a clipped section gets a truncation note."""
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
        # Count only newly seen siblings so the completeness check compares like with like.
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


def _external_sources(results: list[dict]) -> list[dict]:
    """Tavily results -> ExternalSource dicts (dedup by URL; ``external`` marks web entries)."""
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
    """Web search when retrieval returned nothing; returns ``(sources, refs)``, empty on failure."""
    outcome = tavily_search(query)
    if not outcome.get("ok"):
        return [], []
    results = outcome.get("results") or []
    return _external_sources(results), _external_refs(results)


def _sources_for_answer(state: RAGState) -> list[dict]:
    """Retrieved chunks -> section-expanded -> table/image-hydrated."""
    chunks = state.get("retrieved_chunks", [])
    sources = _expand_to_sections(chunks, state.get("scope"))
    sources = hydrate_table_stubs(sources)
    sources = hydrate_image_stubs(sources)
    return sources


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
    """One user-facing progress line for a tool call (no chunk ids or paths)."""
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
    if name == "read_page":
        raw_pages = args.get("pages")
        pages = sorted(
            {p for p in raw_pages if isinstance(p, int) and p > 0}
        ) if isinstance(raw_pages, list) else []
        if not pages:
            return "Reading pages…"
        if len(pages) == 1:
            return f"Reading page {pages[0]}…"
        shown = ", ".join(str(p) for p in pages[:5])
        if len(pages) > 5:
            shown += f" (+{len(pages) - 5} more)"
        return f"Reading pages {shown}…"
    if name == "web_search":
        text = str(args.get("query") or "").strip()
        return (
            f'Searching the web for: "{text}"…' if text else "Searching the web…"
        )
    if name in ("inspect_image", "list_images"):
        return "Viewing images in the document…"
    return "Running a lookup tool…"


def _available_documents(state: RAGState) -> list[str]:
    """File names in the folder for the ``<available_documents>`` block (read from disk)."""
    scope = state.get("scope")
    if not scope:
        return []
    try:
        return list_files(scope)
    except OSError as error:
        logger.warning("answer_node: document manifest unavailable (%s)", error)
        return []


def generate_answer(
    query: str,
    context: str,
    thinking: bool = False,
    available_documents: list[str] | None = None,
) -> str:
    """Plain-generation answer path used when tool calling is disabled or falls back."""
    task = "answer_thinking" if thinking else "answer"
    return _generate(
        build_answer_prompt(query, context, available_documents),
        max_tokens=MAX_TOKENS[task],
        thinking=thinking,
    )


@observe("answer_node", capture_output=False)
def answer_node(state: RAGState) -> dict:
    """Answer from hydrated sources with a bounded tool loop; tables are inlined first, plain generation on provider tool failure."""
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
    stats = ToolLoopStats()
    if TOOL_LOOP_MAX_ROUNDS > 0:
        tools = _answer_tools(state)
        if tools:
            ctx = _tool_context(state)
            # Static rules in ``system``, data in ``user``; keep the prefix stable for caching.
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
                    logger.warning("answer_node: tool loop fallback (%s)", fallback)
                    break
                calls = result.get("tool_calls") or []
                if not calls:
                    content = str(result.get("content") or "").strip()
                    if _text_tool_call(content):
                        # Provider rendered the call as text: answer through plain generation instead.
                        stats.text_tool_calls += 1
                        fallback = "text tool call in content"
                        logger.warning("answer_node: tool loop fallback (%s)", fallback)
                        break
                    emit_status("Composing the answer…")
                    answer = content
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
                        # Surface web citations to the UI (the LLM only sees the tool message).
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
        # Zero-tool path: no tools advertised, disabled, or provider failed.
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
        text_tool_calls=stats.text_tool_calls,
        external_fallback=proactive_web_used,
        available_documents=len(available_documents),
    )

    return {
        "context": context,
        "answer": answer,
        "sources": sources,
        "external_sources": external_sources,
    }
