"""The tool registry: decorator, schema export and bounded dispatch.

Tools register themselves at import time with ``@register_tool``. The reasoning
graph then asks the registry for the OpenAI/OpenRouter schema list and dispatches
model-requested calls by name.

Two invariants keep the LLM in a safe sandbox:

* the model only supplies *arguments* — paths and directories come from
  :class:`~app.tools.base.ToolContext`, injected by the caller;
* every result is truncated to ``ToolSpec.max_output_chars`` so a single call
  cannot blow the answer context.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.tracing import tool_span

from .base import ToolContext, ToolHandler, ToolSpec

_REGISTRY: dict[str, ToolSpec] = {}

# Neutral suffix appended when a result hits the per-tool character cap.
_TRUNCATION_NOTE = "\n\n_(Tool output truncated at the configured limit.)_"


def _normalize_name(name: str) -> str:
    """OpenAI tool names must match ``^[a-zA-Z0-9_-]{1,64}$``."""
    value = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError(
            f"Invalid tool name {name!r}: use 1-64 letters, digits, '_' or '-'."
        )
    return value


def register_tool(
    name: str | None = None,
    *,
    description: str = "",
    args_schema: type[BaseModel],
    enabled: bool = True,
    max_output_chars: int = 8000,
):
    """Decorator registering a handler as an agent tool.

    The handler signature is ``(args: <args_schema>, ctx: ToolContext) -> Any``.
    ``args_schema`` is a Pydantic ``BaseModel`` subclass; its JSON Schema is
    exported verbatim so provider-side function calling and our own dispatch
    share one contract.
    """

    def decorator(handler: ToolHandler) -> ToolHandler:
        tool_name = _normalize_name(name or handler.__name__)
        if tool_name in _REGISTRY:
            raise ValueError(f"Tool {tool_name!r} is already registered.")
        _REGISTRY[tool_name] = ToolSpec(
            name=tool_name,
            description=description or (handler.__doc__ or "").strip(),
            args_schema=args_schema,
            handler=handler,
            enabled=enabled,
            max_output_chars=max(1, int(max_output_chars)),
        )
        # Expose the spec on the handler so callers can reach it without a lookup.
        handler.tool_spec = _REGISTRY[tool_name]  # type: ignore[attr-defined]
        return handler

    return decorator


def get_tool(name: str) -> ToolSpec | None:
    return _REGISTRY.get(name)


def all_tools(*, include_disabled: bool = False) -> list[ToolSpec]:
    specs = list(_REGISTRY.values())
    if include_disabled:
        return specs
    return [spec for spec in specs if spec.enabled]


def get_openai_tools(*, include_disabled: bool = False) -> list[dict]:
    """OpenAI/OpenRouter ``tools`` payload for every enabled tool."""
    return [spec.schema() for spec in all_tools(include_disabled=include_disabled)]


def _render_result(result: Any) -> str:
    """Turn a handler return value into the string placed in the tool message."""
    if result is None:
        return "null"
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(result)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - len(_TRUNCATION_NOTE))
    cut = text[:keep]
    if "\n" in cut:
        cut = cut.rsplit("\n", 1)[0]
    return cut + _TRUNCATION_NOTE


def _span_update(span: Any, **fields: Any) -> None:
    """Best-effort span update; tracing must never break a tool call."""
    try:
        span.update(**fields)
    except Exception:
        pass


def execute_tool(name: str, args_json: str | dict | None, ctx: ToolContext) -> str:
    """Validate arguments and run one tool, returning a bounded string.

    ``args_json`` is the raw JSON string from the provider's ``tool_calls``
    entry (or an already-decoded dict). Errors are returned as JSON so the model
    can see what went wrong and recover, rather than raising into the graph.
    """
    spec = _REGISTRY.get(name)
    if spec is None:
        return _truncate(
            json.dumps(
                {"error": f"Unknown tool {name!r}.", "available": sorted(_REGISTRY)}
            ),
            spec.max_output_chars if spec else 2000,
        )

    raw: Any = args_json
    if isinstance(args_json, str):
        text = args_json.strip() or "{}"
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as error:
            return _truncate(
                json.dumps({"error": f"Invalid JSON arguments: {error}"}),
                spec.max_output_chars,
            )
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        return _truncate(
            json.dumps({"error": "Tool arguments must be a JSON object."}),
            spec.max_output_chars,
        )

    try:
        args = spec.args_schema.model_validate(raw)
    except ValidationError as error:
        return _truncate(
            json.dumps(
                {
                    "error": "Invalid arguments.",
                    "details": error.errors(
                        include_url=False, include_context=False, include_input=False
                    ),
                }
            ),
            spec.max_output_chars,
        )

    with tool_span(spec.name, args.model_dump()) as span:
        try:
            result = spec.handler(args, ctx)
        except Exception as error:  # tools must never crash the answer turn
            output = _truncate(
                json.dumps({"error": f"{type(error).__name__}: {error}"}),
                spec.max_output_chars,
            )
            _span_update(span, output=output, level="ERROR")
            return output
        output = _truncate(_render_result(result), spec.max_output_chars)
        _span_update(span, output=output)
        return output


