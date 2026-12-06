"""LLM provider access: plain and tool-calling generation.

Generation always goes through OpenRouter and normalizes to the same small API
so the rest of the reasoning package does not care where an answer came from:

* ``_generate``            — plain text round.
* ``_generate_with_tools`` — one round that may emit OpenAI-style tool calls.

Model cooldown/backoff lives here too; it is provider policy, not graph policy.
"""

import json
import os
import re
import time
from dataclasses import dataclass

import requests

from app.core.config import (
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


# Models that recently failed are skipped for a while, so every call does not
# waste time re-trying a model that is rate-limited or down.
_MODEL_COOLDOWN: dict[str, float] = {}
COOLDOWN_SECONDS = MODEL_COOLDOWN_SECONDS


# Rough characters per token for mixed prose. Deliberately pessimistic: an
# over-estimate only splits the prompt a little earlier than needed.
CHARS_PER_TOKEN = 3

# Headroom kept for the prompt wrapper (instructions, field labels) and for
# JSON/markdown noise in the input text.
CONTEXT_RESERVE_TOKENS = 1024


def context_window(model: str) -> int:
    """Input+output context size for one model id (default when unknown)."""
    return int(OPENROUTER_CONTEXT_WINDOWS.get(model, DEFAULT_CONTEXT_WINDOW))


def min_context_window(models: list[str] | None = None) -> int:
    """Smallest window across a fallback chain.

    Any model in the chain can end up serving the request, so a prompt sized from
    the first (or biggest) model would overflow when the call falls back.
    """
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
    """How many input characters fit alongside ``max_tokens`` of output.

    Computed from the smallest context window in the chain, so callers can size a
    single-pass prompt instead of hardcoding a character limit.
    """
    usable = min_context_window(models) - int(max_tokens) - int(reserve_tokens)
    return max(0, usable) * CHARS_PER_TOKEN


def _ready_models(models: list[str]) -> list[str]:
    now = time.time()
    ready = [m for m in models if _MODEL_COOLDOWN.get(m, 0.0) <= now]
    return ready or list(models)  # all cooling down -> try anyway


def _cooldown(model: str) -> None:
    _MODEL_COOLDOWN[model] = time.time() + COOLDOWN_SECONDS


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
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        # Same routing contract as the tool call (no silent provider fallback).
        "provider": {"allow_fallbacks": True, "require_parameters": True},
        "reasoning": {"enabled": bool(thinking)},
    }

    last_error = "no models configured"
    for model in models:
        payload["model"] = model
        for attempt in range(max_retries):
            response = requests.post(url, headers=headers, json=payload, timeout=GENERATION_TIMEOUT)

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"{model}: HTTP {response.status_code}"
                if attempt == max_retries - 1:
                    _cooldown(model)
                    print(f"generate: {model} failed ({last_error}), cooling down {COOLDOWN_SECONDS}s")
                    break
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else GENERATION_BACKOFF_BASE * (2**attempt)
                print(f"generate: {model} retry {attempt + 1}/{max_retries} after {delay:.0f}s (HTTP {response.status_code})")
                time.sleep(delay)
                continue

            response.raise_for_status()
            body = response.json()
            choice = (body.get("choices") or [{}])[0]
            content = (choice.get("message", {}).get("content") or "").strip()

            if content:
                used = body.get("model", model)
                provider = body.get("provider")
                suffix = f" (provider={provider})" if provider else ""
                print(f"generate: used model {used}{suffix}")
                return content

            # Empty content: usually a flaky provider, or reasoning tokens ate the
            # budget. Retry the same model before giving up on it.
            last_error = f"{model}: empty content"
            print(
                f"generate: {model} empty "
                f"(finish={choice.get('finish_reason')}, usage={body.get('usage')})"
            )
            if attempt < max_retries - 1:
                time.sleep(GENERATION_EMPTY_RETRY_DELAY)
                continue
            _cooldown(model)
            break

    raise RuntimeError(f"generate(openrouter) failed for all models: {last_error}")


def _generate(
    prompt: str,
    models: list[str] | None = None,
    max_tokens: int = 4096,
    system: str | None = None,
    thinking: bool = False,
) -> str:
    """Send a raw prompt to OpenRouter.

    ``system`` is sent as a real system message; ``thinking`` turns on model
    reasoning for this call (answer generation only — the fast router
    helpers keep it off).
    """
    return _generate_openrouter(
        prompt,
        models=models,
        max_tokens=max_tokens,
        system=system,
        thinking=thinking,
    )


# Status codes meaning "this provider/model cannot use tools at all". On these we
# return ok=False and let the caller fall back to plain generation instead of
# retrying the same request.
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
    """True when a round put a tool call in ``content`` instead of ``tool_calls``.

    Some OpenRouter endpoints do not advertise ``tools``; when the router
    falls back to one of them the model renders the call with its prompt
    template (``<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>``,
    Hermes/Athene style, or an fenced ``{"tool": ...}`` object). That is not an
    answer, so the loop must not accept it as final text.
    """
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
    """One provider round with OpenAI-style tools; returns a structured result.

    Result shape: ``{"ok": bool, "content": str, "tool_calls": [call, ...]}``.
    ``ok=False`` means the request failed in a way the caller must handle
    (tool use unsupported, malformed arguments from a provider, all retries
    exhausted). Retryable statuses keep the existing backoff/cooldown policy.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "error": "Set OPENROUTER_API_KEY to use the OpenRouter provider.",
        }
    models = _ready_models(models or OPENROUTER_GENERATION_MODELS)
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        # Pin to endpoints that honour ``tools``: ``allow_fallbacks`` alone can
        # silently route to a provider without function calling, which then
        # renders tool calls as ``<tool_call>`` text in ``content``.
        "provider": {"allow_fallbacks": True, "require_parameters": True},
        "reasoning": {"enabled": bool(thinking)},
        "tools": tools,
        "tool_choice": tool_choice or "auto",
    }

    last_error = "no models configured"
    for model in models:
        payload["model"] = model
        for attempt in range(max_retries):
            response = requests.post(
                url, headers=headers, json=payload, timeout=GENERATION_TIMEOUT
            )

            if response.status_code in _TOOL_UNSUPPORTED_STATUS:
                last_error = f"{model}: HTTP {response.status_code} (tools unsupported)"
                print(f"generate_with_tools: {model} rejected tools ({last_error})")
                break  # try the next model in the chain

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"{model}: HTTP {response.status_code}"
                if attempt == max_retries - 1:
                    _cooldown(model)
                    print(f"generate_with_tools: {model} failed ({last_error})")
                    break
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after
                    else GENERATION_BACKOFF_BASE * (2**attempt)
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                # Non-retryable client error: another model may accept tools.
                last_error = f"{model}: HTTP {response.status_code}"
                break

            try:
                body = response.json()
            except ValueError as error:
                last_error = f"{model}: invalid JSON response ({error})"
                break

            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = (message.get("content") or "").strip()
            tool_calls = _tool_calls_from_choice(choice)
            if not content and not tool_calls:
                # Empty round: usually a flaky provider. Retry the same model.
                last_error = f"{model}: empty content"
                if attempt < max_retries - 1:
                    time.sleep(GENERATION_EMPTY_RETRY_DELAY)
                    continue
                _cooldown(model)
                break
            return {
                "ok": True,
                "content": content,
                "tool_calls": tool_calls,
                "model": body.get("model", model),
            }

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
    """Run one OpenRouter round that may emit OpenAI-style ``tool_calls``.

    Always returns ``{"ok", "content", "tool_calls", "error"?}``. Callers fall
    back to plain generation when ``ok`` is False.
    """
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
    """Read one image with a vision model; same cooldown/backoff as generation.

    Raises ``RuntimeError`` when every model fails.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY to use the OpenRouter provider.")
    chain = _ready_models(models or OPENROUTER_VISION_MODELS)
    if not chain:
        raise RuntimeError("No vision models configured (settings.images.vision_models).")
    budget = int(
        max_tokens if max_tokens is not None else settings.images.vision_max_tokens
    )
    url = f"{settings.images.vision_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    timeout = settings.images.vision_timeout

    last_error = "no models configured"
    for model in chain:
        payload = _vision_payload(prompt, image_data_url, model, budget)
        for attempt in range(GENERATION_MAX_RETRIES):
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"{model}: HTTP {response.status_code}"
                if attempt == GENERATION_MAX_RETRIES - 1:
                    _cooldown(model)
                    break
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after
                    else GENERATION_BACKOFF_BASE * (2**attempt)
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                # Rejected images: try the next vision model.
                last_error = f"{model}: HTTP {response.status_code}"
                break

            try:
                body = response.json()
            except ValueError as error:
                last_error = f"{model}: invalid JSON response ({error})"
                break

            text = _image_content_text(body)
            if text:
                print(f"describe_image: used model {body.get('model', model)}")
                return text

            last_error = f"{model}: empty content"
            if attempt < GENERATION_MAX_RETRIES - 1:
                time.sleep(GENERATION_EMPTY_RETRY_DELAY)
                continue
            _cooldown(model)
            break

    raise RuntimeError(f"describe_image(openrouter) failed for all models: {last_error}")
