"""Self-query section resolution.

Given a question and a document outline, decide which canonical section ids the
user is asking about. A cheap deterministic gate avoids a model call for the
common case, then the utility model maps the wording to ids. The result is used
as a metadata filter, never as raw heading matching.
"""

import json
import re

from app.core.config import (
    MAX_TOKENS,
    OPENROUTER_UTILITY_MODELS,
    SECTION_IDS_MAX,
    SECTION_QUERY_MIN_TITLE_CHARS,
    SECTION_QUERY_MIN_TITLE_WORDS,
)
from app.core.prompts import build_section_route_prompt
from app.core.sections import split_section_number
from app.reasoning.generation import _generate


def _section_ids_from_response(raw: str, sections: list[dict]) -> list[str]:
    """Parse/validate the resolver's JSON, with a transparent title fallback."""
    valid = {str(section.get("id")): section for section in sections if section.get("id")}
    candidates: list[str] = []
    is_section_request: bool | None = None

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            flag = data.get("is_section_request")
            if isinstance(flag, bool):
                is_section_request = flag
            elif isinstance(flag, str) and flag.strip().lower() in ("true", "false"):
                is_section_request = flag.strip().lower() == "true"
            value = data.get("section_ids") or data.get("sections") or data.get("ids")
            if isinstance(value, str):
                candidates = [part.strip() for part in value.split(",") if part.strip()]
            elif isinstance(value, list):
                candidates = [str(item) for item in value]

    # An explicit "this is not a section request" always wins, even if the model
    # also emitted ids by mistake.
    if is_section_request is False:
        return []

    # Tolerate a bare list / comma-separated ids, and expand a value like
    # "s4, s4.1" if it slipped through as one string.
    expanded: list[str] = []
    for candidate in candidates:
        found = re.findall(r"\bs\d+(?:\.\d+)*\b", str(candidate))
        expanded.extend(found or [str(candidate)])
    if not expanded:
        expanded = re.findall(r"\bs\d+(?:\.\d+)*\b", raw)
    if not expanded and raw.strip() and raw.strip().upper() != "NONE":
        # Rare fallback: the model echoed a title instead of an id.
        target = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
        for section in sections:
            title = re.sub(
                r"[^a-z0-9]+", " ", str(section.get("title", "")).lower()
            ).strip()
            if title and (title == target or title in target or target in title):
                expanded = [str(section.get("id"))]
                break

    titles = {
        re.sub(r"[^a-z0-9]+", " ", str(section.get("title", "")).lower()).strip(): str(
            section.get("id")
        )
        for section in sections
        if section.get("id")
    }

    selected: list[str] = []
    for section_id in expanded:
        section_id = str(section_id).strip()
        if section_id not in valid:
            # The model may have returned a title inside the JSON; map it.
            key = re.sub(r"[^a-z0-9]+", " ", section_id.lower()).strip()
            section_id = titles.get(key, "")
            if not section_id:
                continue
        if section_id in selected:
            continue
        # A parent already covers its descendants; do not ask for both.
        if any(section_id.startswith(parent + ".") for parent in selected):
            continue
        selected = [
            parent for parent in selected if not parent.startswith(section_id + ".")
        ]
        selected.append(section_id)
    return selected[:SECTION_IDS_MAX]


# A cheap, deterministic gate in front of the resolver. The primary signals are
# language-independent: a section number (4.1, A.1, or a bare number that matches
# a number in THIS document) or a multi-word title from THIS document. The
# English/Vietnamese structural words are only an accelerator; they are not the
# contract. The resolver itself is multilingual once it is called.
_SECTION_WORD = re.compile(
    # Do not match a compound like "cross-section" or "sectional".
    r"(?<![\w-])(section|sections|subsection|chapter|mục|phần|chương)(?![\w-])",
    re.IGNORECASE,
)
# Dotted number, optionally letter-prefixed: 4.1, 2.3.1, A.1, B.2.
_DOTTED_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z]?\d+(?:\.\d+)+(?![A-Za-z0-9])"
)
# Bare number, including CJK adjacency ("第4章"), but not a model version
# ("GPT-4", "model4"). Used only when the number exists in the outline.
_BARE_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.-])(\d+)(?![A-Za-z0-9_])"
)


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _looks_like_section_query(query: str, sections: list[dict]) -> bool:
    query = query or ""
    if _SECTION_WORD.search(query) or _DOTTED_NUMBER.search(query):
        return True

    # A bare number is a section reference only when it matches a number that
    # actually exists in this document. This works across languages:
    # "section 4", "chapitre 4", "Abschnitt 4", "第4章", "mục 4".
    section_numbers = {
        str(section.get("number") or "").strip()
        for section in sections
        if str(section.get("number") or "").strip()
    }
    for match in _BARE_NUMBER.finditer(query):
        if match.group(1) in section_numbers:
            return True

    normalized_query = _normalize_text(query)
    for section in sections:
        title = str(section.get("title") or "")
        _, title_without_number = split_section_number(title)
        candidate = _normalize_text(title_without_number or title)
        # A single generic word ("State", "Memory", "Results") is too weak a
        # signal; require a specific multi-word title.
        if len(candidate) < SECTION_QUERY_MIN_TITLE_CHARS or len(candidate.split()) < SECTION_QUERY_MIN_TITLE_WORDS:
            continue
        if candidate in normalized_query:
            return True
    return False


def resolve_section(query: str, title: str, sections: list[dict]) -> list[str]:
    """Self-query: which canonical section(s) is the user asking about?

    ``sections`` is the flattened outline (``id``, ``title``, ``level``). The
    model returns ids, so the result is a metadata filter rather than raw heading
    matching. A parent id intentionally expands to its whole subtree in
    ``section_chunks``; multiple ids support "compare section 3 and section 4".
    """
    if not sections or not _looks_like_section_query(query, sections):
        return []

    outline_lines = []
    for section in sections:
        level = max(int(section.get("level") or 1), 1)
        outline_lines.append(
            "  " * (level - 1)
            + f"[{section.get('id')}] {section.get('title', '')}"
        )
    prompt = build_section_route_prompt(title, "\n".join(outline_lines), query)
    try:
        raw = _generate(
            prompt, models=OPENROUTER_UTILITY_MODELS, max_tokens=MAX_TOKENS["resolve_section"]
        ).strip()
    except Exception as error:
        print(f"resolve_section failed, skipping section filter: {error}")
        return []
    if not raw or raw.strip().upper().startswith("NONE"):
        return []
    return _section_ids_from_response(raw, sections)
