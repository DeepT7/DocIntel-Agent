"""Deterministic section matching (no model call).

Maps a short reference to one outline id. First unique hit wins: exact id,
then exact number (only if it exists in this outline), then exact title.
Ambiguity returns candidates instead of guessing.
"""

from __future__ import annotations

import re
import unicodedata

# Section numbers as they appear in a heading: "4", "4.1", "A.1", "B.2.3". The
# optional letter prefix is what keeps "A.1" from collapsing to "1".
# A leading capital letter is only a section prefix when it is a single letter
# immediately followed by the number and sits at a word boundary ("A.1", "B.2.3").
# Lowercase words ("s4.1" ids, "GPT-4") never produce a number this way.
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:([A-Z])\.(\d+(?:\.\d+)*)|(\d+(?:\.\d+)*))(?![A-Za-z0-9])"
)
_WHITESPACE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Lowercase, strip diacritics, collapse punctuation and whitespace."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return _WHITESPACE.sub(" ", re.sub(r"[^a-z0-9]+", " ", without_marks.lower())).strip()


def _numbers_in(text: str) -> list[str]:
    """Section-like numbers mentioned in ``text``, in order, de-duplicated."""
    found: list[str] = []
    for match in _NUMBER_RE.finditer(text or ""):
        letter, tail, plain = match.groups()
        value = f"{letter}.{tail}" if letter else (plain or "")
        value = value.rstrip(".")
        if value and value not in found:
            found.append(value)
    return found


def _entry(section: dict) -> dict:
    number = str(section.get("number") or "").strip()
    return {
        "id": str(section.get("id") or ""),
        "title": str(section.get("title") or ""),
        "number": number,
        # False marks a heading with no printed number: the model must use the
        # id, because "section 3" cannot identify it.
        "has_number": bool(number),
        "level": int(section.get("level") or 1),
        "breadcrumb": str(section.get("breadcrumb") or "") or str(
            section.get("title") or ""
        ),
    }


def _ranked_entry(section: dict, reason: str) -> dict:
    entry = _entry(section)
    entry["match"] = reason
    return entry


def _ambiguous(input_text: str, candidates: list[dict]) -> dict:
    return {
        "ok": False,
        "error": "ambiguous",
        "query": input_text,
        "message": (
            "This reference matches more than one section. Use the breadcrumb to "
            "tell them apart, then call read_section again with one exact id."
        ),
        "candidates": candidates,
    }


def _missing(input_text: str) -> dict:
    return {
        "ok": False,
        "error": "not_found",
        "query": input_text,
        "message": (
            "No section matched this reference. Call list_sections to see the "
            "available sections, then retry with an exact id or number."
        ),
    }


def match_section(reference: str, sections: list[dict]) -> dict:
    """Map one short reference onto a canonical section.

    Returns ``{"ok": True, "section": {...}, "match": "<rule>"}`` on a unique hit,
    or an error dict (``ambiguous`` / ``not_found`` / ``empty``) the model can act
    on. ``sections`` is the flattened outline (``id``, ``title``, ``number``,
    ``level``, ``breadcrumb``) from ``flatten_sections``.
    """
    text = (reference or "").strip()
    if not text:
        return {"ok": False, "error": "empty", "message": "section is required."}
    if not sections:
        return _missing(text)

    # 1. exact id
    for section in sections:
        if str(section.get("id") or "") == text:
            return {"ok": True, "section": _entry(section), "match": "id"}

    # 2. exact number, only when the number exists in this outline
    by_number = {str(s.get("number") or "").strip(): s for s in sections}
    matched_numbers = [n for n in _numbers_in(text) if n in by_number]
    if matched_numbers:
        # The longest reference wins: "A.1" also yields "1", but the section the
        # user named is A.1, not section 1.
        target = max(matched_numbers, key=len)
        hits = [s for s in sections if str(s.get("number") or "").strip() == target]
        if len(hits) == 1:
            return {"ok": True, "section": _entry(hits[0]), "match": "number"}
        return _ambiguous(
            text, [_ranked_entry(s, "number") for s in hits]
        )

    # 3. exact title after normalization
    wanted = _normalize(text)
    if wanted:
        hits = [s for s in sections if _normalize(s.get("title") or "") == wanted]
        if len(hits) == 1:
            return {"ok": True, "section": _entry(hits[0]), "match": "title"}
        if len(hits) > 1:
            return _ambiguous(text, [_ranked_entry(s, "title") for s in hits])

    return _missing(text)
