"""Canonical section tree built from each chunk's materialized section path."""

from __future__ import annotations

import re

# Bump OUTLINE_VERSION (app/core/config/ingestion.py) when the tree shape changes.

_MARKDOWN_MARKS = re.compile(r"\*+")
_WHITESPACE = re.compile(r"\s+")
# Leading section number ("2.1", "A.1") followed by whitespace + title.
_SECTION_NUMBER = re.compile(r"^((?:\d+|[A-Za-z])(?:\.\d+)*)\.?\s+(.+)$")


def clean_heading(text: str) -> str:
    """Return a display heading without Markdown emphasis and extra spaces."""
    cleaned = _MARKDOWN_MARKS.sub(" ", text or "")
    return _WHITESPACE.sub(" ", cleaned).strip()


def split_section_number(text: str) -> tuple[str, str]:
    """Split ``"4.1 Setup"`` into ``("4.1", "Setup")``; number is empty if absent."""
    match = _SECTION_NUMBER.match(text or "")
    if not match:
        return "", (text or "").strip()
    return match.group(1), match.group(2).strip()


def _node(
    section_id: str,
    title: str,
    level: int,
    number: str = "",
    synthetic: bool = False,
) -> dict:
    return {
        "id": section_id,
        "title": title,
        "level": max(int(level or 1), 1),
        "number": number,
        "synthetic": bool(synthetic),
        "children": [],
    }


def _child_number(parent_number: str, parent: dict) -> str:
    """Derive ``parent.number.index`` for an unnumbered child (empty if parent has none)."""
    parent_number = str(parent_number or "").strip()
    if not parent_number:
        return ""
    index = len(parent.get("children") or []) + 1
    return f"{parent_number}.{index}"


def build_section_tree(chunks: list[dict]) -> list[dict]:
    """Build the nested outline from chunk section metadata (full ancestor paths)."""
    nodes: dict[str, dict] = {}
    roots: list[dict] = []

    for chunk in chunks:
        ids = list(chunk.get("section_ancestors") or [])
        if not ids:
            # Tolerate a single-section chunk (e.g. hand-built test data).
            section_id = chunk.get("section_id")
            if not section_id:
                continue
            ids = [section_id]
        titles = list(chunk.get("section_titles") or [])
        depths = list(chunk.get("section_depths") or [])
        numbers = list(chunk.get("section_numbers") or [])

        for index, section_id in enumerate(ids):
            if not section_id or section_id in nodes:
                continue
            title = (
                str(titles[index]).strip()
                if index < len(titles) and titles[index]
                else section_id
            )
            level = depths[index] if index < len(depths) else index + 1
            number = numbers[index] if index < len(numbers) else ""
            if not number:
                number = split_section_number(title)[0]
            parent_id = ids[index - 1] if index > 0 else None
            if not number and parent_id and parent_id in nodes:
                number = _child_number(nodes[parent_id].get("number"), nodes[parent_id])
            node = _node(
                section_id,
                title,
                level,
                number,
                synthetic=section_id == "s0" and title == "Overview",
            )
            nodes[section_id] = node

            if parent_id and parent_id in nodes:
                nodes[parent_id]["children"].append(node)
            else:
                roots.append(node)

    return roots


def flatten_sections(tree: list[dict]) -> list[dict]:
    """Depth-first flattened outline with ``breadcrumb`` (no ``children`` key)."""
    flat: list[dict] = []

    def walk(nodes: list[dict], ancestors: list[str]) -> None:
        for node in nodes:
            title = node.get("title", "")
            number = node.get("number", "")
            flat.append(
                {
                    "id": node.get("id", ""),
                    "title": title,
                    "level": int(node.get("level") or 1),
                    "number": number,
                    "breadcrumb": " > ".join([*ancestors, title]) if title else "",
                }
            )
            walk(node.get("children") or [], [*ancestors, title] if title else ancestors)

    walk(tree or [], [])
    return flat


def render_outline(tree: list[dict]) -> str:
    """Compact indented text for a card (levels use the tree depth)."""
    lines: list[str] = []

    def walk(nodes: list[dict]) -> None:
        for node in nodes:
            level = max(int(node.get("level") or 1), 1)
            lines.append("  " * (level - 1) + f"- {node.get('title', '')}")
            walk(node.get("children") or [])

    walk(tree or [])
    return "\n".join(lines)
