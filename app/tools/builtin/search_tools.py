"""External web search via Tavily plus the ``web_search`` agent tool."""

from __future__ import annotations

import json

import requests
from pydantic import BaseModel, Field

from app.core.config import WEB_SEARCH_TOOL_MAX_CHARS, settings
from app.tools.base import ToolContext
from app.tools.registry import register_tool

_WEB = settings.web_search

_MISSING_KEY = "Web search is unavailable: set TAVILY_API_KEY."
# Keep serialized JSON safely under max_output_chars so registry._truncate never
# cuts mid-JSON and breaks downstream citation parsing.
_MAX_OUTPUT_CHARS = WEB_SEARCH_TOOL_MAX_CHARS


class WebSearchArgs(BaseModel):
    """Arguments for ``web_search``."""

    query: str = Field(description="Search query for the public web.")
    max_results: int = Field(
        default=5, ge=1, le=5, description="Number of results to return (1-5)."
    )


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "…"


def tavily_search(query: str, max_results: int | None = None) -> dict:
    """Query Tavily and return ``{"ok": bool, "results": [...], "error": str}``."""
    query = (query or "").strip()
    if not query:
        return {"ok": False, "results": [], "error": "Query must not be empty."}

    api_key = _WEB.tavily_api_key.strip()
    if not api_key:
        return {"ok": False, "results": [], "error": _MISSING_KEY}

    limit = min(int(max_results or _WEB.max_results), _WEB.max_results)
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": _WEB.search_depth,
        "max_results": limit,
        "include_answer": False,
        "include_raw_content": False,
    }
    try:
        response = requests.post(_WEB.tavily_url, json=payload, timeout=_WEB.timeout)
        response.raise_for_status()
        body = response.json()
    except requests.RequestException as error:
        return {"ok": False, "results": [], "error": f"Web search request failed: {error}"}
    except ValueError as error:
        return {"ok": False, "results": [], "error": f"Web search returned invalid JSON: {error}"}

    results: list[dict] = []
    for item in body.get("results") or []:
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        results.append(
            {
                "title": str(item.get("title") or url).strip(),
                "url": url,
                "content": _truncate(str(item.get("content") or ""), _WEB.result_max_chars),
            }
        )
    if not results:
        return {"ok": False, "results": [], "error": "Web search returned no results."}
    return {"ok": True, "results": results, "error": ""}


def _fit_json_budget(outcome: dict, max_chars: int = _MAX_OUTPUT_CHARS) -> dict:
    """Shrink result snippets or drop trailing results so JSON stays within ``max_chars``."""
    rendered = json.dumps(outcome, ensure_ascii=False, default=str)
    if len(rendered) <= max_chars or not outcome.get("ok"):
        return outcome

    results = [dict(item) for item in (outcome.get("results") or [])]
    while results:
        candidate = {**outcome, "results": results}
        rendered = json.dumps(candidate, ensure_ascii=False, default=str)
        excess = len(rendered) - max_chars
        if excess <= 0:
            return candidate
        # Trim the longest content snippet first so all URLs stay preserved when possible.
        longest = max(range(len(results)), key=lambda i: len(str(results[i].get("content") or "")))
        content = str(results[longest].get("content") or "")
        if content:
            new_limit = max(0, len(content) - max(excess, 64))
            results[longest]["content"] = _truncate(content, new_limit) if new_limit else ""
        else:
            results.pop()
    return {**outcome, "results": []}


@register_tool(
    "web_search",
    description=(
        "Search the public web for current information when the documents do not "
        "cover the question. Returns JSON with ok, error, and a results list of "
        "titled snippets and source URLs."
    ),
    args_schema=WebSearchArgs,
    max_output_chars=_MAX_OUTPUT_CHARS,
)
def web_search_handler(args: WebSearchArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``web_search`` tool."""
    outcome = tavily_search(args.query, args.max_results)
    return _fit_json_budget(outcome)
