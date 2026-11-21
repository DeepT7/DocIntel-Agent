"""Builtin agent tools and pipeline helpers.

Importing this package registers every builtin tool with the registry. New tool
modules go here so ``import app.tools`` alone populates the catalog.
"""

from . import image_tools, insight_tools, search_tools, table_tools  # noqa: F401

__all__ = ["image_tools", "insight_tools", "search_tools", "table_tools"]
