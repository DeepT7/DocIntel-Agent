"""External web-search provider settings (Tavily)."""

from .base import ConfigGroup, env_str


class WebSearchSettings(ConfigGroup):
    # Key read from the legacy ``TAVILY_API_KEY`` env name.
    tavily_api_key: str = env_str("TAVILY_API_KEY")
    tavily_url: str = "https://api.tavily.com/search"
    # "basic" or "advanced" Tavily search depth.
    search_depth: str = "basic"
    # Default/ceiling for results returned to the caller.
    max_results: int = 5
    # Per-result character cap so one turn cannot flood the answer context.
    result_max_chars: int = 1200
    # Network timeout for the Tavily request.
    timeout: float = 20.0
    # Outer JSON output cap for the ``web_search`` tool.
    tool_max_chars: int = 16000
