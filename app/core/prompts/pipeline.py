"""Ingestion / evaluation pipeline prompts: cards, insights, condensation, judging."""

from ._render import _fill

# --------------------------------------------------------------------------- #
# Follow-up condensation (multi-turn)
# --------------------------------------------------------------------------- #
CONDENSE_PROMPT = """Given the conversation so far and a follow-up question, rewrite the \
follow-up into a single, self-contained question that can be used to search a \
documentation index.
Keep the original language, all entities, and the full intent. Do not answer the \
question. Do not repeat or quote the follow-up question. If it is already \
self-contained, return it unchanged.
Return ONLY the rewritten question, with no preamble, on one line.

Conversation:
__HISTORY__

Follow-up question: __QUESTION__

Standalone question:
"""


def build_condense_prompt(question: str, history_text: str) -> str:
    return _fill(CONDENSE_PROMPT, question=question, history=history_text)


# --------------------------------------------------------------------------- #
# Answer-level evaluation (LLM-as-judge)
# --------------------------------------------------------------------------- #
JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented QA system.
Score the ANSWER on three criteria, each an integer from 1 to 5.

1. faithfulness: every factual claim in the ANSWER is supported by the RETRIEVED CONTEXT.
   - 5 = fully supported; 1 = mostly invented / unsupported.
2. answer_relevance: the ANSWER directly and completely addresses the QUESTION.
   - 5 = on-topic and complete; 1 = off-topic or does not answer.
3. citation_accuracy: sources cited in the ANSWER actually support the claims attributed to them.
   - 5 = all citations correct; 1 = citations wrong; use 3 if no citations are present.

Respond with ONLY a flat JSON object with exactly these keys:
{"faithfulness": <int>, "faithfulness_reason": "<string>",
 "answer_relevance": <int>, "answer_relevance_reason": "<string>",
 "citation_accuracy": <int>, "citation_accuracy_reason": "<string>"}

QUESTION:
__QUESTION__

RETRIEVED CONTEXT:
__CONTEXT__

ANSWER:
__ANSWER__
"""


def build_judge_prompt(question: str, context: str, answer: str) -> str:
    return _fill(JUDGE_PROMPT, question=question, context=context, answer=answer)


# --------------------------------------------------------------------------- #
# Insights: per-source summary artifacts (map-reduce)
# --------------------------------------------------------------------------- #
# An "insight" is a cached, reusable summary of one document. It is produced in
# one pass for short documents and map-reduce for long ones, then stored and
# cited like any other source. Inspired by Open Notebook's Insight concept.
INSIGHT_SINGLE_PROMPT = """Summarize the following document in the document's own
language. Preserve numbers, proper nouns and technical terms. Use Markdown so the
summary stays readable and structured.

Title: __TITLE__

Document:
__TEXT__
"""

INSIGHT_MAP_PROMPT = """Summarize this section of the document "__TITLE__" in the
document's own language. Keep only substantive content.

Section:
__TEXT__
"""

INSIGHT_REDUCE_PROMPT = """Merge the section summaries below into one coherent summary
of the document "__TITLE__" in the document's own language. Remove duplication and
keep the result readable. Use Markdown.

Section summaries:
__PARTIALS__
"""


def build_insight_single_prompt(title: str, text: str) -> str:
    return _fill(INSIGHT_SINGLE_PROMPT, title=title, text=text)


def build_insight_map_prompt(title: str, text: str) -> str:
    return _fill(INSIGHT_MAP_PROMPT, title=title, text=text)


def build_insight_reduce_prompt(title: str, partials: list[str]) -> str:
    joined = "\n\n".join(f"- {part.strip()}" for part in partials if part.strip())
    return _fill(INSIGHT_REDUCE_PROMPT, title=title, partials=joined)


# --------------------------------------------------------------------------- #
# Document Registry: a per-file "card" (title, summary, keywords/entities)
# --------------------------------------------------------------------------- #
# Built once after indexing. Lets a file be found by *what it talks about* even
# when no chunk names it (e.g. "the Docker setup guide" for a file that only says
# "Open port 8502"). Also feeds document routing and gives the answer model a
# cheap overview without reading every chunk.
#
# The caller truncates __TEXT__ (``CARD_SINGLE_PASS_CHARS``, see
# ``capabilities/registry.py``): a card is a lookup key, not an index, so a long
# document costs only its opening text here. Whole-document depth belongs to the
# insight prompts above, which budget against the model's context window and fall
# back to map-reduce.
DOCUMENT_CARD_PROMPT = """Create a compact "document card" for one file so it can be found later by what it talks about, even when a chunk never names the file.

File name: __FILE_NAME__

Document:
__TEXT__

Return ONLY a JSON object, no prose:
{"title": "<the document's real title, in its own language>",
 "summary": "<3-5 sentences: what it is about, main topics, key facts/numbers>",
 "keywords": ["<5-12 important entities/terms: product names, versions, years, projects, people>"]}

JSON:"""


def build_document_card_prompt(file_name: str, text: str) -> str:
    return _fill(DOCUMENT_CARD_PROMPT, file_name=file_name or "(unknown)", text=text)
