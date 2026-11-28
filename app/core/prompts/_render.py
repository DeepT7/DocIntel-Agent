"""Placeholder filling shared by every prompt module.

Templates use explicit ``__NAME__`` tokens. ``_fill`` substitutes them in ONE
regex pass, so a substituted value is never rescanned: a document containing a
literal ``__TEXT__`` stays unchanged.
"""

import re

_PLACEHOLDER_RE = re.compile(r"__([A-Z0-9_]+)__")


def _fill(template: str, **values) -> str:
    resolved = {key.upper(): str(value) for key, value in values.items()}

    def replace(match: re.Match) -> str:
        return resolved.get(match.group(1), match.group(0))

    return _PLACEHOLDER_RE.sub(replace, template)


def _block(template: str) -> str:
    """An optional policy block, followed by one blank line.

    An absent block returns ``""`` so the shared body has no stray gap.
    """
    text = template.strip("\n")
    return f"{text}\n\n" if text else ""
