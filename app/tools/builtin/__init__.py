"""Builtin agent tools and pipeline helpers.

Importing this package registers every builtin tool with the registry. New tool
modules go here so ``import app.tools`` alone populates the catalog.
"""

from . import (  # noqa: F401
    image_tools,
    insight_tools,
    keyword_tools,
    search_tools,
    section_tools,
    table_tools,
)

__all__ = [
    "image_tools",
    "insight_tools",
    "keyword_tools",
    "search_tools",
    "section_tools",
    "table_tools",
]
