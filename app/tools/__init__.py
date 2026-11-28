"""Modular agent tools for the reasoning graph.

Layout::

    base.py            ToolContext + ToolSpec (schema contract)
    registry.py        @register_tool, get_openai_tools(), execute_tool()
    builtin/table_tools.py   table helpers + read_raw_table tool
    builtin/image_tools.py   image helpers + list_images / inspect_image tools
    builtin/section_tools.py section helpers + list_sections / read_section tools
    builtin/section_match.py deterministic "reference -> section id" matching

Importing ``app.tools`` imports ``app.tools.builtin`` so every builtin tool is
registered exactly once. Other subsystems extend the catalog by dropping a module
under ``app/tools/builtin/`` and importing it from ``builtin/__init__.py``.
"""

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
