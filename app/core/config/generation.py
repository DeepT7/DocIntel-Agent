"""LLM models, generation retry behaviour, token budgets and history windows."""

from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import NoDecode

from .base import (
    OPENROUTER_BASE_URL,
    ConfigGroup,
    env_str,
    split_csv,
)

_DEFAULT_GENERATION_MODELS = (
    "z-ai/glm-4.7-flash,"
    "nvidia/nemotron-3-super-120b-a12b:free,"
    "qwen/qwen3-30b-a3b-instruct-2507"
)
_DEFAULT_UTILITY_MODELS = "qwen/qwen3-30b-a3b-instruct-2507"

# Context window (input + output, in tokens) per model id. Only models whose
# window differs from the conservative default need an entry. A model missing
# from this table is assumed to be ``default_context_window`` so an unknown id
# degrades to the safe side instead of overflowing silently.
_DEFAULT_CONTEXT_WINDOWS = (
    "z-ai/glm-4.7-flash=131072,"
    "nvidia/nemotron-3-super-120b-a12b:free=131072,"
    "qwen/qwen3-30b-a3b-instruct-2507=262144"
)


def _parse_context_windows(value: object) -> dict[str, int]:
    """``"model=tokens,model=tokens"`` -> ``{model: tokens}``; pass dicts through.

    Malformed or non-positive entries are dropped so a typo cannot make the
    budget negative; callers always fall back to the default window.
    """
    if isinstance(value, dict):
        pairs = value.items()
    else:
        pairs = []
        for item in str(value or "").split(","):
            if "=" not in item:
                continue
            name, _, size = item.rpartition("=")
            pairs.append((name, size))
    windows: dict[str, int] = {}
    for name, size in pairs:
        model = str(name).strip()
        try:
            tokens = int(str(size).strip())
        except (TypeError, ValueError):
            continue
        if model and tokens > 0:
            windows[model] = tokens
    return windows


class ModelSettings(ConfigGroup):
    # Legacy alias; generation runs through the OpenRouter chains below. External
    # web search no longer needs a Gemini model (it uses Tavily).
    default_model: str = "gemini-3.5-flash"

    openrouter_base_url: str = OPENROUTER_BASE_URL

    # Fallback chain, tried in order (each entry is a model id).
    openrouter_generation_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: split_csv(
            env_str(
                "OPENROUTER_GENERATION_MODELS", default=_DEFAULT_GENERATION_MODELS
            )
        )
    )
    # Fast, non-reasoning models for auxiliary tasks (condense, classify, ...).
    openrouter_utility_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: split_csv(
            env_str("OPENROUTER_UTILITY_MODELS", default=_DEFAULT_UTILITY_MODELS)
        )
    )
    # Context window per model id, in tokens. Used to size prompts instead of a
    # fixed character budget, because the model that answers may be any entry of
    # the fallback chain.
    context_windows: Annotated[dict[str, int], NoDecode] = Field(
        default_factory=lambda: _parse_context_windows(
            env_str(
                "OPENROUTER_CONTEXT_WINDOWS", default=_DEFAULT_CONTEXT_WINDOWS
            )
        )
    )
    # Assumed window for a model missing from ``context_windows``.
    default_context_window: int = 32768

    @field_validator(
        "openrouter_generation_models", "openrouter_utility_models", mode="before"
    )
    @classmethod
    def _parse_models(cls, value: object) -> object:
        return split_csv(value)

    @field_validator("context_windows", mode="before")
    @classmethod
    def _parse_windows(cls, value: object) -> object:
        return _parse_context_windows(value)


class GenerationSettings(ConfigGroup):
    max_retries: int = 3
    timeout: int = 180
    backoff_base: float = 3.0
    empty_retry_delay: float = 2.0
    cooldown_seconds: int = 300


class TokenSettings(ConfigGroup):
    """Per-task ``max_tokens`` budgets.

    ``as_dict()`` preserves the historical ``MAX_TOKENS["answer"]`` access
    pattern while new code can use ``settings.tokens.answer``.
    """

    answer: int = 700
    # Thinking mode needs a larger output budget: hidden reasoning tokens are
    # billed inside the same completion and would otherwise starve the answer.
    answer_thinking: int = 2000
    no_context: int = 1200
    no_context_thinking: int = 2200
    chat_node: int = 200
    condense: int = 128
    classify_intent: int = 8
    resolve_section: int = 120
    route: int = 600
    table_tool: int = 200
    document_card: int = 700
    insight_single: int = 900
    insight_map: int = 400
    insight_reduce: int = 900

    def as_dict(self) -> dict[str, int]:
        return self.model_dump()


class HistorySettings(ConfigGroup):
    # Window sizes are counts of messages, not turns.
    max_messages: int = 6
    max_messages_route: int = 4
    max_messages_classify: int = 4
