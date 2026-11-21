"""External web search via Tavily + the ``web_search`` agent tool.

The reasoning graph has no Google-Search grounding path anymore. When local
retrieval is weak and the caller opted into web search, ``external_search_node``
calls :func:`tavily_search` directly; the same search is also exposed to the LLM
as the ``web_search`` tool so it can ask for more context mid-answer.

The provider is queried over plain HTTP (``requests`` is already a dependency),
so no extra SDK is required. Everything here degrades to a readable error string
when the key is missing or the network fails: the graph must never crash on a
failed search.
"""

from __future__ import annotations

import requests
from pydantic import BaseModel, Field

from app.core.config import settings
from app.tools.base import ToolContext
from app.tools.registry import register_tool

_WEB = settings.web_search

_MISSING_KEY = "Web search is unavailable: set TAVILY_API_KEY."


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
    """Query Tavily and return ``{"ok": bool, "results": [...], "error": str}``.

    Results are ``{"title", "url", "content"}`` dicts built from Tavily's
    pre-extracted ``content`` field (no raw HTML is requested).
    """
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


def format_web_results(results: list[dict]) -> str:
    """Render search results as compact Markdown for an LLM prompt."""
    blocks = []
    for item in results:
        title = item.get("title") or item.get("url")
        blocks.append(f"[{title}]({item.get('url')})\n{item.get('content') or ''}".strip())
    return "\n\n".join(blocks)


def web_search_handler(args: WebSearchArgs, ctx: ToolContext) -> str:
    """Handler for the registered ``web_search`` tool."""
    outcome = tavily_search(args.query, args.max_results)
    if not outcome["ok"]:
        return f"Web search failed. {outcome['error']}"
    return format_web_results(outcome["results"])


register_tool(
    "web_search",
    description=(
        "Search the public web for current information when the documents do not "
        "cover the question. Returns a short Markdown list of titled results with "
        "extracted snippets and source URLs."
    ),
    args_schema=WebSearchArgs,
    max_output_chars=8000,
)(web_search_handler)
