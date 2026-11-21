"""Tool framework primitives: the execution context and the tool spec.

This package separates two concerns that used to live in one place:

* **Pipeline helpers** — deterministic functions the reasoning graph calls on its
  own (table stub hydration, image stub annotation, "Table N" reference parsing).
  They stay in ``app/tools/builtin/*`` next to the tool they support.
* **Agent tools** — functions the *LLM* chooses to call. Each is declared with a
  Pydantic argument model and registered so the reasoning graph can advertise an
  OpenAI/OpenRouter-compatible JSON Schema and dispatch calls by name.

``ToolContext`` carries server-side state (asset directories, the active scope)
that the model must never have to fill in. It is injected by the caller
(``answer_node``), not exposed in any schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

# A tool handler receives its validated argument model plus the context, and
# returns either a string (rendered into the tool message) or a JSON-able dict.
ToolHandler = Callable[[BaseModel, "ToolContext"], Any]


@dataclass(frozen=True)
class ToolContext:
    """Server-side state handed to every tool call.

    ``index_dir``/``scope_dir`` are hidden from the model: the tool resolves raw
    assets relative to them, so the LLM never invents or guesses a path. Both are
    optional so tests and offline callers can run without a mounted index.
    """

    index_dir: Path | None = None
    scope_dir: str | None = None
    # Free-form extras for tools that need more context later (e.g. doc_paths).
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def assets_dir(self) -> Path | None:
        """``<index_dir>/assets`` — the table/image asset store."""
        if self.index_dir is None:
            return None
        return Path(self.index_dir) / "assets"


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool: its advertised name/description and handler."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: ToolHandler
    # When False the tool stays registered (so tests/future stages can use it)
    # but is omitted from ``get_openai_tools()`` — the LLM cannot call it yet.
    enabled: bool = True
    # Hard cap on the rendered tool result, to protect the answer context.
    max_output_chars: int = 8000

    def schema(self) -> dict:
        """OpenAI/OpenRouter ``tools[]`` entry for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }
