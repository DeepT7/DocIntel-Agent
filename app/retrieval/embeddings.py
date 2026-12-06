"""Embedding client.

Batches text through OpenRouter with retry. Embeddings are deterministic, so
they are cached by text hash in SQLite (see ``embedding_cache_store``).
"""

import os
import re
import time

from dotenv import load_dotenv
import requests

from app.core.config import (
    EMBED_BASE_DELAY,
    EMBED_MAX_RETRIES,
    EMBED_REQUEST_TIMEOUT,
    OPENROUTER_BASE_URL,
    OPENROUTER_EMBEDDING_MODEL,
    RETRYABLE_STATUS_CODES,
)

load_dotenv()

# Re-exported under the original names so the rest of this module does not
# change; the canonical values live in config.
MAX_RETRIES = EMBED_MAX_RETRIES
BASE_DELAY = EMBED_BASE_DELAY

# Network errors that never carry an HTTP status but are worth retrying.
_RETRYABLE_EXCEPTIONS = (requests.ConnectionError, requests.Timeout)


def _openrouter_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY before using the OpenRouter provider.")
    return api_key


def _is_retryable(error: Exception) -> bool:
    """True for transient network errors and the configured retryable statuses."""
    if isinstance(error, _RETRYABLE_EXCEPTIONS):
        return True
    match = re.search(r"HTTP (\d{3})", str(error))
    return bool(match) and int(match.group(1)) in RETRYABLE_STATUS_CODES


def _embed_batch_openrouter(
    texts: list[str],
    model: str = OPENROUTER_EMBEDDING_MODEL,
) -> list[list[float]]:
    """Embed a batch through OpenRouter's OpenAI-compatible embeddings endpoint."""
    url = f"{OPENROUTER_BASE_URL}/embeddings"
    headers = {
        "Authorization": f"Bearer {_openrouter_key()}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "input": texts}

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=EMBED_REQUEST_TIMEOUT)
            if response.status_code in RETRYABLE_STATUS_CODES:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            response.raise_for_status()
            data = response.json().get("data", [])
            if len(data) != len(texts):
                raise ValueError(f"Expected {len(texts)} embeddings, got {len(data)}")
            data.sort(key=lambda item: item.get("index", 0))
            return [list(item["embedding"]) for item in data]
        except Exception as error:
            if attempt == MAX_RETRIES - 1 or not _is_retryable(error):
                raise
            delay = BASE_DELAY * (2**attempt)
            print(f"embed_batch(openrouter) retry {attempt + 1}/{MAX_RETRIES} after {delay:.0f}s: {error}")
            time.sleep(delay)

    raise RuntimeError("embed_batch(openrouter) failed after retries.")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts through OpenRouter."""
    return _embed_batch_openrouter(texts)


def record_model() -> str:
    """Model string stored alongside embeddings, used to scope the cache."""
    return OPENROUTER_EMBEDDING_MODEL
