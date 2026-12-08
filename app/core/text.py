"""Text sanitisation: strip lone surrogates that break UTF-8 encoding."""


def clean_text(value):
    """Return ``value`` free of lone surrogates (no-op for valid text)."""
    if not isinstance(value, str):
        return value
    try:
        return value.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    except UnicodeEncodeError:
        # Lone high surrogates are not handled by surrogateescape.
        return value.encode("utf-8", "replace").decode("utf-8", "replace")


def clean_data(value):
    """Recursively sanitise strings inside dicts, lists and tuples."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {
            (clean_text(k) if isinstance(k, str) else k): clean_data(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [clean_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clean_data(item) for item in value)
    return value