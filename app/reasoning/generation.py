"""LLM provider access (OpenRouter): plain and tool-calling generation plus cooldown/backoff."""

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import requests

from app.core.config import (
    CHARS_PER_TOKEN,
    CONTEXT_RESERVE_TOKENS,
    DEFAULT_CONTEXT_WINDOW,
    GENERATION_BACKOFF_BASE,
    GENERATION_EMPTY_RETRY_DELAY,
    GENERATION_MAX_RETRIES,
    GENERATION_TIMEOUT,
    MODEL_COOLDOWN_SECONDS,
    OPENROUTER_BASE_URL,
    OPENROUTER_CONTEXT_WINDOWS,
    OPENROUTER_GENERATION_MODELS,
    OPENROUTER_VISION_MODELS,
    RETRYABLE_STATUS_CODES,
)
from app.core.config import settings


# Recently failed models are skipped briefly to avoid retrying a down/rate-limited model.
logger = logging.getLogger(__name__)
_MODEL_COOLDOWN: dict[str, float] = {}
COOLDOWN_SECONDS = MODEL_COOLDOWN_SECONDS


def context_window(model: str) -> int:
    """Input+output context size for one model id (default when unknown)."""
    return int(OPENROUTER_CONTEXT_WINDOWS.get(model, DEFAULT_CONTEXT_WINDOW))


def min_context_window(models: list[str] | None = None) -> int:
    """Smallest window across a fallback chain (any model may serve the request)."""
    chain = list(models or OPENROUTER_GENERATION_MODELS)
    if not chain:
        return int(DEFAULT_CONTEXT_WINDOW)
    return min(context_window(model) for model in chain)


def prompt_char_budget(
    max_tokens: int,
    models: list[str] | None = None,
    *,
    reserve_tokens: int = CONTEXT_RESERVE_TOKENS,
) -> int:
    """Input character budget given ``max_tokens`` output, sized from the smallest window."""
    usable = min_context_window(models) - int(max_tokens) - int(reserve_tokens)
    return max(0, usable) * CHARS_PER_TOKEN


def _ready_models(models: list[str]) -> list[str]:
    now = time.time()
    ready = [m for m in models if _MODEL_COOLDOWN.get(m, 0.0) <= now]
    return ready or list(models)  # all cooling down -> try anyway


def _cooldown(model: str) -> None:
    _MODEL_COOLDOWN[model] = time.time() + COOLDOWN_SECONDS


def _openrouter_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _post_openrouter(
    models: list[str],
    build_payload,
    parse_body,
    *,
    url: str,
    headers: dict[str, str],
    timeout: float,
    max_retries: int,
    label: str,
    raise_on_http_error: bool = False,
    break_statuses: set[int] | frozenset[int] = frozenset(),
) -> tuple[Any | None, str]:
    """Try ``models`` in order with retry/backoff/cooldown; return ``(result, last_error)``."""
    last_error = "no models configured"
    for model in models:
        payload = build_payload(model)
        for attempt in range(max_retries):
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)

            if response.status_code in break_statuses:
                last_error = f"{model}: HTTP {response.status_code} (tools unsupported)"
                logger.warning("%s: %s rejected tools (%s)", label, model, last_error)
                break

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"{model}: HTTP {response.status_code}"
                if attempt == max_retries - 1:
                    _cooldown(model)
                    logger.warning(
                        "%s: %s failed (%s), cooling down %ss",
                        label,
                        model,
                        last_error,
                        COOLDOWN_SECONDS,
                    )
                    break
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after
                    else GENERATION_BACKOFF_BASE * (2**attempt)
                )
                logger.warning(
                    "%s: %s retry %d/%d after %.0fs (HTTP %s)",
                    label,
                    model,
                    attempt + 1,
                    max_retries,
                    delay,
                    response.status_code,
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                if raise_on_http_error:
                    response.raise_for_status()
                last_error = f"{model}: HTTP {response.status_code}"
                break

            try:
                body = response.json()
            except ValueError as error:
                last_error = f"{model}: invalid JSON response ({error})"
                break

            parsed = parse_body(body, model)
            if parsed is not None:
                return parsed, ""

            last_error = f"{model}: empty content"
            if attempt < max_retries - 1:
                time.sleep(GENERATION_EMPTY_RETRY_DELAY)
                continue
            _cooldown(model)
            break

    return None, last_error


def _generate_openrouter(
    prompt: str,
    models: list[str] | None = None,
    max_retries: int = GENERATION_MAX_RETRIES,
    max_tokens: int = 4096,
    system: str | None = None,
    thinking: bool = False,
) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY to use the OpenRouter provider.")
    models = _ready_models(models or OPENROUTER_GENERATION_MODELS)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    base_payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        # Same routing contract as the tool call (no silent provider fallback).
        "provider": {"allow_fallbacks": True, "require_parameters": True},
        "reasoning": {"enabled": bool(thinking)},
    }

    def parse_body(body: dict, model: str) -> str | None:
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message", {}).get("content") or "").strip()
        if content:
            used = body.get("model", model)
            provider = body.get("provider")
            suffix = f" (provider={provider})" if provider else ""
            logger.info("generate: used model %s%s", used, suffix)
            return content
        logger.warning(
            "generate: %s empty (finish=%s, usage=%s)",
            model,
            choice.get("finish_reason"),
            body.get("usage"),
        )
        return None

    result, last_error = _post_openrouter(
        models,
        lambda model: {**base_payload, "model": model},
        parse_body,
        url=f"{OPENROUTER_BASE_URL}/chat/completions",
        headers=_openrouter_headers(api_key),
        timeout=GENERATION_TIMEOUT,
        max_retries=max_retries,
        label="generate",
        raise_on_http_error=True,
    )
    if result is None:
        raise RuntimeError(f"generate(openrouter) failed for all models: {last_error}")
    return result


def _generate(
    prompt: str,
    models: list[str] | None = None,
    max_tokens: int = 4096,
    system: str | None = None,
    thinking: bool = False,
) -> str:
    """Send a raw prompt to OpenRouter (``thinking`` enables model reasoning)."""
    return _generate_openrouter(
        prompt,
        models=models,
        max_tokens=max_tokens,
        system=system,
        thinking=thinking,
    )


# Status codes meaning "this provider/model cannot use tools"; caller falls back to plain generation.
_TOOL_UNSUPPORTED_STATUS = {400, 404, 405, 422, 501}


def _tool_calls_from_choice(choice: dict) -> list[dict]:
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    return [call for call in calls if isinstance(call, dict)]


@dataclass
class ToolLoopStats:
    """Cross-round counters for one ``answer_node`` tool loop."""

    text_tool_calls: int = 0


def _text_tool_call(content: str) -> bool:
    """True when a round put a tool call in ``content`` instead of ``tool_calls`` (not a final answer)."""
    text = (content or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if "<tool_call>" in lowered or "<tool_calls" in lowered:
        return True
    if "tool_use" in lowered or "invoke name=" in lowered:
        return True
    fenced = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    if fenced.startswith("{"):
        try:
            parsed = json.loads(fenced)
        except ValueError:
            return False
        return isinstance(parsed, dict) and (
            "tool_calls" in parsed or "tool" in parsed
        )
    return False


def _generate_with_tools_openrouter(
    messages: list[dict],
    tools: list[dict],
    *,
    models: list[str] | None = None,
    max_retries: int = GENERATION_MAX_RETRIES,
    max_tokens: int = 4096,
    thinking: bool = False,
    tool_choice: str | None = None,
) -> dict:
    """One provider round with tools; returns ``{"ok", "content", "tool_calls", "error"?}``."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "error": "Set OPENROUTER_API_KEY to use the OpenRouter provider.",
        }
    models = _ready_models(models or OPENROUTER_GENERATION_MODELS)
    base_payload: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        # Pin to endpoints that honour ``tools`` so a fallback provider does not
        # render tool calls as ``<tool_call>`` text.
        "provider": {"allow_fallbacks": True, "require_parameters": True},
        "reasoning": {"enabled": bool(thinking)},
        "tools": tools,
        "tool_choice": tool_choice or "auto",
    }

    def parse_body(body: dict, model: str) -> dict | None:
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = (message.get("content") or "").strip()
        tool_calls = _tool_calls_from_choice(choice)
        if not content and not tool_calls:
            return None
        return {
            "ok": True,
            "content": content,
            "tool_calls": tool_calls,
            "model": body.get("model", model),
        }

    result, last_error = _post_openrouter(
        models,
        lambda model: {**base_payload, "model": model},
        parse_body,
        url=f"{OPENROUTER_BASE_URL}/chat/completions",
        headers=_openrouter_headers(api_key),
        timeout=GENERATION_TIMEOUT,
        max_retries=max_retries,
        label="generate_with_tools",
        break_statuses=_TOOL_UNSUPPORTED_STATUS,
    )
    if result is not None:
        return result

    return {
        "ok": False,
        "content": "",
        "tool_calls": [],
        "error": f"generate_with_tools(openrouter) failed: {last_error}",
    }


def _generate_with_tools(
    messages: list[dict],
    tools: list[dict],
    *,
    models: list[str] | None = None,
    max_tokens: int = 4096,
    thinking: bool = False,
    tool_choice: str | None = None,
) -> dict:
    """Run one OpenRouter round that may emit ``tool_calls``; callers fall back on ``ok=False``."""
    if not tools:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "error": "no tools advertised",
        }
    return _generate_with_tools_openrouter(
        messages,
        tools,
        models=models,
        max_tokens=max_tokens,
        thinking=thinking,
        tool_choice=tool_choice,
    )


def _vision_payload(
    prompt: str, image_data_url: str, model: str, max_tokens: int
) -> dict:
    """OpenRouter chat payload carrying one image plus a text instruction."""
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "provider": {"allow_fallbacks": True},
        "reasoning": {"enabled": False},
    }


def _image_content_text(body: dict) -> str:
    """Flatten a vision choice's ``content`` (string or parts list) to text."""
    choice = (body.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return str(content or "").strip()


def _describe_image(
    image_data_url: str,
    prompt: str,
    *,
    models: list[str] | None = None,
    max_tokens: int | None = None,
) -> str:
    """Read one image with a vision model; raises ``RuntimeError`` if all models fail."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY to use the OpenRouter provider.")
    chain = _ready_models(models or OPENROUTER_VISION_MODELS)
    if not chain:
        raise RuntimeError("No vision models configured (settings.images.vision_models).")
    budget = int(
        max_tokens if max_tokens is not None else settings.images.vision_max_tokens
    )

    def parse_body(body: dict, model: str) -> str | None:
        text = _image_content_text(body)
        if not text:
            return None
        logger.info("describe_image: used model %s", body.get("model", model))
        return text

    text, last_error = _post_openrouter(
        chain,
        lambda model: _vision_payload(prompt, image_data_url, model, budget),
        parse_body,
        url=f"{settings.images.vision_base_url}/chat/completions",
        headers=_openrouter_headers(api_key),
        timeout=settings.images.vision_timeout,
        max_retries=GENERATION_MAX_RETRIES,
        label="describe_image",
    )
    if text is not None:
        return text

    raise RuntimeError(f"describe_image(openrouter) failed for all models: {last_error}")
