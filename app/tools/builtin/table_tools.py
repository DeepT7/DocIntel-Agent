"""Table pipeline helpers + the ``read_raw_table`` agent tool.

Split of responsibilities:

*Pipeline helpers* (deterministic, called by ``rag_graph`` on its own):
  ``extract_table_references``  — "Table 2" / "Bảng 3.1" parsing for locking.
  ``render_table_markdown``     — raw rows -> Markdown, truncated for context.
  ``hydrate_table_stubs``       — append raw rows to retrieved stubs inline.
  ``table_chunk_from_raw``      — raw table -> ``RetrievedChunk`` shaped dict.
  ``available_tables``          — Document Card table manifest.

*Agent tool* (the LLM calls this when context is truncated or a table is missing):
  ``read_raw_table(asset_id, row_keyword, limit)`` — registered via
  ``@register_tool``; reads the raw JSON table from the asset store and returns
  headers + rows (optionally filtered by a row keyword, capped by ``limit``).

Nothing here mutates the index: hydration only produces new chunk dicts, so the
graph stays safe to retry.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import (
    TABLE_MAX_CHARS,
    TABLE_MAX_ROWS,
)
from app.core.scope import normalize_root
from app.ingestion.extract import table_markdown
from app.ingestion import raw_assets
from app.tools.base import ToolContext
from app.tools.registry import register_tool

# "Table 2", "Table 2.1", "Bảng A.1", "table 3a". The number shape matches the
# caption regex used at ingestion (chunking.TABLE_RE), so payload values line up.
_TABLE_REF_RE = re.compile(
    r"(?<![\w-])(?:table|bảng|bang)\s*([A-Za-z]?\.?\d+(?:\.\d+)*[a-z]?)(?![\w])",
    re.IGNORECASE,
)

_TABLE_ID_RE = re.compile(r"[0-9a-f]{32}_[A-Za-z0-9.\-]+_t\d+")

# The default inline row budget: tables up to this size are hydrated fully and
# need no tool call. Larger tables keep their first rows plus a tool hint.


# --------------------------------------------------------------------------- #
# Raw asset reader (module-level binding so tests can patch this name)
# --------------------------------------------------------------------------- #
read_raw_table = raw_assets.read_raw_table


# --------------------------------------------------------------------------- #
# Pipeline helpers (deterministic)
# --------------------------------------------------------------------------- #
def _number_variants(number: str) -> list[str]:
    """Case variants so "table a.1" matches a stored "A.1" caption."""
    value = (number or "").strip().rstrip(".")
    if not value:
        return []
    return list(dict.fromkeys([value, value.upper(), value.lower()]))


def extract_table_references(query: str) -> list[str]:
    """Distinct table numbers named by the message, in order and de-duplicated."""
    numbers: list[str] = []
    seen: set[str] = set()
    for match in _TABLE_REF_RE.finditer(query or ""):
        for variant in _number_variants(match.group(1)):
            if variant not in seen:
                seen.add(variant)
                numbers.append(variant)
    return numbers


def _tool_hint(table_id: str, row_keyword: str = "") -> str:
    """Instruction appended to truncated tables so the LLM knows how to fetch."""
    args = f'{{"asset_id": "{table_id}"'
    if row_keyword:
        args += f', "row_keyword": "{row_keyword}"'
    args += "}"
    return (
        "_(Truncated: call the `read_raw_table` tool to read the remaining rows, "
        f"e.g. `read_raw_table({args})`.)_"
    )


def render_table_markdown(
    table: dict | None,
    *,
    max_rows: int = TABLE_MAX_ROWS,
    max_chars: int = TABLE_MAX_CHARS,
    tool_hint: bool = True,
) -> str:
    """Render raw rows as Markdown, truncating very large tables.

    When a table exceeds ``max_rows``/``max_chars`` the output ends with a
    ``read_raw_table`` hint (unless ``tool_hint=False``), so the answer model can
    request the remainder instead of silently losing rows.
    """
    if not table:
        return ""
    rows = table.get("rows") or []
    if not rows:
        return ""

    table_id = str(table.get("table_id") or "")
    body_rows = max(len(rows) - 1, 0)
    limit = max(1, max_rows)
    shown = rows[: limit + 1]  # header + limited body
    markdown = table_markdown(shown)
    truncated_rows = body_rows > limit
    if truncated_rows:
        remaining = body_rows - limit
        note = (
            f"\n\n_(Showing {limit} of {body_rows} rows; "
            f"{remaining} more rows available via table id `{table_id}`.)_"
        )
        if tool_hint:
            note += "\n" + _tool_hint(table_id)
        markdown += note
    if len(markdown) > max_chars:
        cut = markdown[:max_chars]
        if "\n" in cut:
            cut = cut.rsplit("\n", 1)[0]
        markdown = cut + (
            f"\n\n_(Table truncated for length; full content available via "
            f"table id `{table_id}`.)_"
        )
        if tool_hint:
            markdown += "\n" + _tool_hint(table_id)
    return markdown


def hydrate_table_stubs(
    chunks: list[dict],
    *,
    max_rows: int = TABLE_MAX_ROWS,
    max_chars: int = TABLE_MAX_CHARS,
    out_dir: Path | None = None,
) -> list[dict]:
    """Append the raw Markdown table to every retrieved ``table_stub``.

    ``rows == []`` means the ingestion kept the content in the stub itself
    (picture-derived tables, for example), so the stub text is left untouched.
    Tables larger than ``max_rows`` keep their first rows plus a ``read_raw_table``
    hint, matching the bounded-tool-loop contract in ``answer_node``.
    """
    hydrated: list[dict] = []
    for chunk in chunks:
        if chunk.get("chunk_type") != "table_stub":
            hydrated.append(chunk)
            continue
        table_id = str(chunk.get("asset_id") or "").strip()
        if not table_id:
            hydrated.append(chunk)
            continue
        try:
            raw = read_raw_table(table_id, out_dir=out_dir)
        except Exception:
            raw = None
        markdown = render_table_markdown(
            raw, max_rows=max_rows, max_chars=max_chars
        )
        if not markdown:
            hydrated.append(chunk)
            continue
        copy = dict(chunk)
        base = str(chunk.get("text") or "").strip()
        copy["text"] = (
            f"{base}\n\nFull table (Markdown):\n{markdown}" if base else markdown
        )
        copy["table_hydrated"] = True
        copy["table_rows"] = max(len(raw.get("rows") or []) - 1, 0)
        hydrated.append(copy)
    return hydrated


def table_chunk_from_raw(raw: dict, *, table_number: str = "") -> dict:
    """A RetrievedChunk-shaped dict for a table fetched by the tool."""
    table_id = raw.get("table_id") or ""
    path = raw.get("path") or ""
    caption = raw.get("caption") or ""
    markdown = render_table_markdown(raw)
    if not markdown:
        markdown = str(raw.get("content") or "").strip()
    heading = f"Table {table_number}".strip() if table_number else "Table"
    text = f"[{heading} | ID: {table_id}]\nCaption: {caption}"
    if markdown:
        text = f"{text}\n\nFull table (Markdown):\n{markdown}"
    return {
        "score": 0.0,
        "semantic_score": 0.0,
        "keyword_score": 0.0,
        "chunk_id": f"table-tool:{table_id}",
        "file_id": raw.get("file_id") or "",
        "doc_type": "local",
        "root": "",
        "path": path,
        "url": path,
        "title": Path(path).stem if path else table_id,
        "file_name": Path(path).name if path else table_id,
        "breadcrumbs": [raw.get("breadcrumb") or "Overview"],
        "section_heading": caption or heading,
        "section_level": 1,
        "section_depth": 1,
        "breadcrumb_levels": [1],
        "section_id": raw.get("section_id") or "",
        "section_ancestors": [raw.get("section_id") or "s0"],
        "section_titles": [raw.get("breadcrumb") or "Overview"],
        "section_depths": [1],
        "section_numbers": [""],
        "section_title_clean": caption or heading,
        "section_number": "",
        "raw_heading": heading,
        "chunk_type": "table_stub",
        "text": text,
        "caption": caption,
        "table_number": table_number or raw.get("table_number") or "",
        "asset_id": table_id,
        "asset_path": f"tables/{raw.get('file_id') or ''}.json",
        "headers": raw.get("headers") or [],
        "row_count": raw.get("row_count", 0),
        "table_rows": raw.get("row_count", 0),
        "table_hydrated": bool(markdown),
    }


def read_raw_table_tool(
    table_id: str, *, out_dir: Path | None = None
) -> dict | None:
    """Read one raw table by id after validating the deterministic id shape."""
    value = (table_id or "").strip()
    if not _TABLE_ID_RE.fullmatch(value):
        return None
    try:
        return read_raw_table(value, out_dir=out_dir)
    except Exception:
        return None


def available_tables(scope: str | None, paths: list[str] | None = None) -> list[dict]:
    """Table metadata from the Document Cards (RAM-cached, no Qdrant scroll)."""
    if not scope:
        return []
    from app.capabilities.registry import list_cards

    wanted = {path for path in (paths or []) if path} or None
    tables: list[dict] = []
    seen: set[str] = set()
    for card in list_cards(normalize_root(scope)):
        path = card.get("path")
        if wanted and path not in wanted:
            continue
        for item in card.get("tables") or []:
            table_id = item.get("table_id")
            if not table_id or table_id in seen:
                continue
            seen.add(table_id)
            tables.append(
                {
                    "table_id": table_id,
                    "table_number": item.get("table_number") or "",
                    "caption": item.get("caption") or "",
                    "headers": item.get("headers") or [],
                    "row_count": item.get("row_count", 0),
                    "path": path,
                    "file_name": card.get("file_name") or Path(path or "").name,
                }
            )
    return tables


def _format_raw_table(
    raw: dict, *, row_keyword: str | None, limit: int
) -> dict:
    """Shape a raw table into a compact tool result (headers + filtered rows)."""
    rows = raw.get("rows") or []
    headers = raw.get("headers") or (rows[0] if rows else [])
    body = rows[1:] if len(rows) > 1 else []
    total = len(body)

    keyword = (row_keyword or "").strip().lower()
    if keyword:
        body = [
            row
            for row in body
            if any(keyword in str(cell).lower() for cell in row)
        ]
    matched = len(body)
    shown = body[: max(1, int(limit))]

    result: dict = {
        "asset_id": raw.get("table_id") or "",
        "table_number": raw.get("table_number") or "",
        "caption": raw.get("caption") or "",
        "headers": headers,
        "rows": shown,
        "row_count": total,
        "rows_returned": len(shown),
        "truncated": len(shown) < matched,
        "path": raw.get("path") or "",
    }
    if keyword:
        result["row_keyword"] = row_keyword
        result["rows_matched"] = matched
    markdown = table_markdown([headers, *shown]) if headers else ""
    if markdown:
        result["markdown"] = markdown
    if len(shown) < matched:
        result["hint"] = (
            "More rows match. Call read_raw_table again with a narrower "
            "row_keyword or a larger limit."
        )
    # Picture-derived tables keep their content in ``content`` when ``rows`` is [].
    if not rows and raw.get("content"):
        result["content"] = raw.get("content")
        result["markdown"] = str(raw.get("content"))
    return result


class ReadRawTableArgs(BaseModel):
    """Arguments for the ``read_raw_table`` tool."""

    asset_id: str = Field(description="Table asset id from the table manifest.")
    row_keyword: str = Field(
        default="", description="Optional substring that keeps matching rows."
    )
    limit: int = Field(
        default=TABLE_MAX_ROWS, ge=1, description="Maximum rows to return."
    )


@register_tool(
    "read_raw_table",
    description=(
        "Return one table's full raw content (headers + rows) by table id. "
        "Use it when a retrieved table stub is truncated or when the needed "
        "table was not retrieved. Optional row_keyword filters rows and limit "
        "caps the row count."
    ),
    args_schema=ReadRawTableArgs,
    max_output_chars=TABLE_MAX_CHARS,
)
def read_raw_table_handler(args: ReadRawTableArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``read_raw_table`` tool."""
    raw = read_raw_table_tool(args.asset_id, out_dir=ctx.assets_dir)
    if not raw:
        return {
            "error": "Table not found or invalid id.",
            "asset_id": args.asset_id,
        }
    return _format_raw_table(
        raw, row_keyword=args.row_keyword, limit=args.limit
    )


