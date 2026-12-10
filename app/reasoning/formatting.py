"""Prompt-context rendering helpers shared by the graph nodes and utilities."""

from app.core.config import HISTORY_MAX_MESSAGES
from app.core.models import RetrievedChunk


def format_context(results: list[RetrievedChunk]) -> str:
    """Render search results as ``[Source N]`` blocks for the answer prompt."""
    context_parts = []
    for i, result in enumerate(results, start=1):
        title = result.get("title", "No Title")
        url = result.get("url", "No URL")
        text = result.get("text", "")
        if result.get("external"):
            # Web result: show the URL instead of section/score.
            context_parts.append(
                f"[Source {i}]\n"
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Text: {text}"
            )
            continue
        section_heading = (
            result.get("section_title_clean") or result.get("section_heading", "")
        )
        breadcrumbs = " > ".join(
            result.get("section_titles") or result.get("breadcrumbs") or []
        )
        score = result.get("score", 0.0)
        # The section id lets the model call read_section without a list_sections trip.
        section_id = result.get("section_id") or ""
        # The number lets it map "mục 2" to a section id (the clean title drops it).
        section_number = str(result.get("section_number") or "").strip()
        number_line = f"Section number: {section_number}\n" if section_number else ""
        page = result.get("page")
        page_line = f"Page: {page}\n" if page is not None else ""
        context_part = (
            f"[Source {i}]\n"
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"{page_line}"
            f"Section: {section_heading}\n"
            f"Section id: {section_id}\n"
            f"{number_line}"
            f"Breadcrumbs: {breadcrumbs}\n"
            f"Score: {score:.4f}\n"
            f"Text: {text}"
        )
        context_parts.append(context_part)

    return "\n\n".join(context_parts)


def format_history(history: list[dict], max_messages: int = HISTORY_MAX_MESSAGES) -> str:
    """Render the most recent turns as plain text for the prompt."""
    lines = []
    for message in history[-max_messages:]:
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)
