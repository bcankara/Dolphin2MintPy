"""Parsing of the ``x0,y0`` crop offset shared by the command line and the window."""

from __future__ import annotations

import re

__all__ = ["parse_offset"]

_OFFSET_RE = re.compile(r"^\s*(\d+)\s*(?:,\s*|\s)\s*(\d+)\s*$")


def parse_offset(text: str) -> tuple[int, int]:
    """Parse ``"x0,y0"`` or ``"x0 y0"`` into ``(x0, y0)``.

    Both values must be non-negative integers. Raises ``ValueError`` otherwise.
    """
    m = _OFFSET_RE.match(text if isinstance(text, str) else "")
    if not m:
        raise ValueError(f"Expected two non-negative integers as 'x0,y0' or 'x0 y0', got {text!r}")
    return int(m.group(1)), int(m.group(2))
