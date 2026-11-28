"""Routing / classification prompts: what a message is about and where to look."""

from ._render import _fill

# --------------------------------------------------------------------------- #
# Intent routing (chat vs document question)
# --------------------------------------------------------------------------- #
# A language-agnostic router: the model classifies intent, so we never enumerate
# greetings/words. Mirrors how LlamaIndex RouterQueryEngine / agent tool-routing
# decide whether a turn needs retrieval.
ROUTE_PROMPT = """You route a message for a document Q&A assistant. Choose exactly one label.

- "chat": social or meta — greetings, thanks, acknowledgements, chit-chat, or
  questions about the assistant / how to use it. No document content is requested.
- "followup": the message continues the current topic and depends on earlier turns.
  It uses pronouns or ellipsis ("it", "they", "that paper", "why?", "and the data?"),
  or asks to compare documents already discussed, or builds on the last answer.
- "question": a new, self-contained question. It should be answered by searching the
  whole collection, and does not depend on earlier turns. Questions about the folder
  itself (listing files, counting documents, what is in the folder, which folder is
  active) are also "question": the answer works from the folder's file list, not
  from document content.

Decide from the latest message; use the recent conversation only to tell a follow-up
from a new question. Answer with exactly one word: chat, followup, or question.

Examples (any language):
- "alo", "hola", "cảm ơn nhé", "ok" -> chat
- "bạn là ai?", "what can you do?" -> chat
- "list all files in this folder", "how many documents do I have?" -> question
- "liệt kê các file trong thư mục này" -> question
- "What datasets did they use?" (after discussing a paper) -> followup
- "why?", "còn short-term thì sao?" -> followup
- "compare the two papers" -> followup
- "Memory trong LangGraph chia thành mấy loại?" -> question
- "What is instruction tuning?" -> question

Recent conversation:
__HISTORY__

Latest message: __QUERY__

Label:"""


def build_route_prompt(query: str, history_text: str) -> str:
    return _fill(ROUTE_PROMPT, query=query, history=history_text or "(none)")


# --------------------------------------------------------------------------- #
# Turn router (self-querying): intent + which documents + sub-queries (Level 3)
# --------------------------------------------------------------------------- #
# ONE call replaces the old intent router *and* the title-matching ``_detect_docs``:
# a fast model reads the message + Document Cards and returns the intent and the
# documents the message is about — chosen by content, not by matching file names.
# ``target_doc_ids: []`` means "the whole folder" (no separate global/specific label).
TURN_ROUTER_PROMPT = """You route one message for a document Q&A assistant and decide which documents it is about.

Documents in the folder (id | file name | summary):
__CARDS__

Currently open documents (from the previous turn):
__CURRENT_DOCS__

Recent conversation:
__HISTORY__

Message: __QUERY__

Return ONLY a JSON object, no prose:
{"intent": "chat" | "followup" | "question",
 "scope_mode": "EXPLICIT_DOCS" | "INHERIT_PREVIOUS" | "GLOBAL_FOLDER",
 "target_doc_ids": [<ids>],
 "rewritten_queries": ["<query>", "<query>"]}
Omit "rewritten_queries" when it would be [].

intent — pick one:
- "chat": social or meta (greeting, thanks, about the assistant). No document content.
- "followup": continues the conversation and depends on earlier turns. It is short, uses pronouns ("it", "they", "that paper", "the two"), or asks "why?", "and the data?", "compare the two". Classify as followup EVEN IF it also looks like a general question.
- "question": a new, self-contained question, including questions about the folder itself (list files, counts, which folder) — the answer works from the file list, so no document content is needed.

scope_mode — pick one; it also decides target_doc_ids (folder-list ids only):
- "EXPLICIT_DOCS": the message names or clearly describes one or more documents (file name, title, or content), including a NEW document that is not currently open. target_doc_ids MUST be non-empty here. If the message combines an open document with a new one ("compare it with C"), include BOTH ids.
- "INHERIT_PREVIOUS": the message continues the current thread (follow-up, deeper detail, "why?", "and the data?") and does NOT introduce a new document. target_doc_ids [] (or the open ids).
- "GLOBAL_FOLDER": the message asks about the whole folder, or switches to a new topic that does not match the currently open documents. target_doc_ids [].

rewritten_queries — only when scope_mode is EXPLICIT_DOCS or INHERIT_PREVIOUS and the answer will search specific documents: 1-3 self-contained search queries; split a comparison into one per side. Stay close to the message; do NOT add facts, numbers, names or constraints. Keep the user's language.

Examples:
- "hello" -> {"intent": "chat", "scope_mode": "GLOBAL_FOLDER", "target_doc_ids": []}
- "list all files in this folder" -> {"intent": "question", "scope_mode": "GLOBAL_FOLDER", "target_doc_ids": []}
- "the paper that imitates proprietary models — what datasets does it build?" -> {"intent": "question", "scope_mode": "EXPLICIT_DOCS", "target_doc_ids": [<its id>], "rewritten_queries": ["<same question>"]}
- (open: a paper) "what datasets did they use?" -> {"intent": "followup", "scope_mode": "INHERIT_PREVIOUS", "target_doc_ids": [], "rewritten_queries": ["<self-contained question>"]}
- (open: a paper) "compare it with <another file>" -> {"intent": "followup", "scope_mode": "EXPLICIT_DOCS", "target_doc_ids": [<open id>, <new id>], "rewritten_queries": ["<about the first>", "<about the second>"]}

JSON:"""


def build_turn_router_prompt(
    query: str,
    history_text: str,
    cards: list[dict],
    current_cards: list[dict] | None = None,
) -> str:
    def render(items: list[dict], with_summary: bool) -> str:
        lines = []
        for card in items:
            parts = [
                f"[{card['id']}] {card.get('file_name') or ''}".strip(),
                card.get("title") or "",
            ]
            if with_summary:
                parts.append(card.get("summary") or "")
            lines.append(" — ".join(part for part in parts if part))
        return "\n".join(lines)

    return _fill(
        TURN_ROUTER_PROMPT,
        cards=render(cards, True) or "(no documents)",
        current_docs=render(current_cards or [], False) or "(none)",
        history=history_text or "(none)",
        query=query,
    )
