"""Prompt-context rendering helpers shared by the graph nodes and utilities."""

from app.core.config import HISTORY_MAX_MESSAGES
from app.core.models import RetrievedChunk


def format_context(results: list[RetrievedChunk]) -> str:
    """
    Format the context from the search results into a string that can be used for answering the question.
    """
    context_parts = []
    for i, result in enumerate(results, start=1):
        title = result.get("title", "No Title")
        url = result.get("url", "No URL")
        text = result.get("text", "")
        if result.get("external"):
            # Web result: no section, breadcrumbs or cosine score to show, and
            # the URL is what the user needs to verify the claim.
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
        # The id lets the model call read_section for this exact section when the
        # context fragment is not enough, without a list_sections round trip.
        section_id = result.get("section_id") or ""
        # The number lets it map "mục 2" straight to a section id; the clean
        # title above is stripped of it, so without this line the model has to
        # list sections just to learn which id carries number 2.
        section_number = str(result.get("section_number") or "").strip()
        number_line = f"Section number: {section_number}\n" if section_number else ""
        context_part = (
            f"[Source {i}]\n"
            f"Title: {title}\n"
            f"URL: {url}\n"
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
