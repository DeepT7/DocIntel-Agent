"""Single-shot answering path (no graph).

``generate_answer`` is the one-call prompt->answer helper used by the graph and
by capabilities. ``answer_question`` is the simple retrieve-then-answer entry
point kept for direct/offline use.
"""

from app.core.config import DEFAULT_TOP_K, MAX_TOKENS
from app.core.models import AnswerResult
from app.core.prompts import build_answer_prompt
from app.reasoning.formatting import format_context
from app.reasoning.generation import _generate
from app.retrieval.retrieve import vector_search


def generate_answer(
    query: str,
    context: str,
    thinking: bool = False,
    available_documents: list[str] | None = None,
) -> str:
    task = "answer_thinking" if thinking else "answer"
    return _generate(
        build_answer_prompt(query, context, available_documents),
        max_tokens=MAX_TOKENS[task],
        thinking=thinking,
    )


def answer_question(query: str, top_k: int = DEFAULT_TOP_K) -> AnswerResult:
    """
    Answer a question based on the retrieved context and return the answer along with relevant context.
    """
    query = query.strip()
    if not query:
        return {
            "query": query,
            "answer": "Question must not be empty.",
            "context": "",
            "sources": [],
        }

    # Search for relevant records
    results = vector_search(query, top_k=top_k)

    if not results:
        return {
            "query": query,
            "answer": "No relevant information found.",
            "context": "",
            "sources": [],
        }

    # Resolve table_stub hits to their raw rows before prompting, so the model
    # sees cell values rather than only the compact stub. Imported here to avoid
    # a cycle (the builtin tools import _generate from this module).
    from app.tools.builtin.image_tools import hydrate_image_stubs
    from app.tools.builtin.table_tools import hydrate_table_stubs

    results = hydrate_table_stubs(results)
    results = hydrate_image_stubs(results)
    context = format_context(results)
    answer = generate_answer(query, context)

    return {
        "query": query,
        "answer": answer,
        "context": context,
        "sources": results,
    }
