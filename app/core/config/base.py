"""Shared base types and helpers for the config package."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict

# Load .env before the legacy-name helpers run; never overrides existing vars.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at import time
    pass

# Fixed endpoint, not a per-machine tunable.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class ConfigGroup(BaseModel):
    """Base class for a group of related settings (``extra="ignore"``)."""

    model_config = ConfigDict(extra="ignore")


def env_str(*names: str, default: str = "") -> str:
    """First non-empty value among ``names`` in the environment, else ``default``.

    Keeps legacy unprefixed env names working alongside the ``DOCINTEL_*`` scheme.
    """
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def split_csv(value: object) -> object:
    """Turn a comma-separated string into a list; pass lists/others through."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return value
