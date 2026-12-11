"""Output post-processing for generated text.

Some models (e.g. Qwen variants) leak Simplified Chinese even when the prompt
asks for Traditional Chinese.  Convert deterministically with OpenCC when it is
installed, otherwise leave the text untouched.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _converter() -> Any | None:
    try:
        import opencc  # type: ignore
    except Exception:
        return None
    try:
        # s2twp: Simplified -> Traditional (Taiwan) with phrase conversion.
        return opencc.OpenCC("s2twp")
    except Exception:
        return None


def to_traditional(text: str) -> str:
    """Convert Simplified Chinese to Traditional (Taiwan) if OpenCC is available."""
    if not text:
        return text
    conv = _converter()
    if conv is None:
        return text
    try:
        return conv.convert(text)
    except Exception:
        return text
