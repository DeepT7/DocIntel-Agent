"""Modular agent tools; importing this package registers all builtin tools."""

from . import builtin  # noqa: F401  (registers builtin tools at import time)
from .base import ToolContext, ToolSpec
from .registry import (
    all_tools,
    execute_tool,
    get_openai_tools,
    get_tool,
    register_tool,
)

__all__ = [
    "ToolContext",
    "ToolSpec",
    "all_tools",
    "execute_tool",
    "get_openai_tools",
    "get_tool",
    "register_tool",
]
