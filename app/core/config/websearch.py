"""External web-search provider settings (Tavily)."""

from .base import ConfigGroup, env_str


class WebSearchSettings(ConfigGroup):
    # Endpoint and key are read from the legacy unprefixed name so a plain
    # ``TAVILY_API_KEY`` in .env works; the key can also be a SecretStr-like
    # string in the environment only (never logged).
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
