"""Tool framework primitives: execution context and tool spec."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from app.core.config import DEFAULT_TOOL_MAX_CHARS

# Handler: receives validated args + context, returns a string or JSON-able dict.
ToolHandler = Callable[[BaseModel, "ToolContext"], Any]


@dataclass(frozen=True)
class ToolContext:
    """Server-side state handed to every tool call (hidden from the model)."""

    index_dir: Path | None = None
    scope_dir: str | None = None
    # Free-form extras for tools that need more context later (e.g. doc_paths).
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def assets_dir(self) -> Path | None:
        """``<index_dir>/assets`` asset store."""
        if self.index_dir is None:
            return None
        return Path(self.index_dir) / "assets"


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool: advertised name/description plus handler."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: ToolHandler
    # When False the tool stays registered but is hidden from the LLM.
    enabled: bool = True
    # Hard cap on the rendered tool result.
    max_output_chars: int = DEFAULT_TOOL_MAX_CHARS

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
