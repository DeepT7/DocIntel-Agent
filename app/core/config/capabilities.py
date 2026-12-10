"""Capability-specific budgets: document cards, insights, workspace."""

from .base import ConfigGroup


class CardSettings(ConfigGroup):
    # Only this much text feeds the card prompt (cards summarize, not index).
    single_pass_chars: int = 14000
    max_keywords: int = 15
    # Filename hash truncation for registry/insight cache files.
    cache_hash_len: int = 8


class WorkspaceSettings(ConfigGroup):
    max_files: int = 300
    folder_picker_timeout_seconds: int = 120
