"""Key lookup (environment, then Colab Secrets) and scrubbing.

Key values are never printed. Every value read here is remembered only so that
`scrub()` can remove it from error messages and reports.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any, Optional, Set

KEY_NAMES = ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY")

_SEEN: Set[str] = set()


def in_colab() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def register_secret(value: Optional[str]) -> None:
    if value and len(value) >= 8:
        _SEEN.add(value)


def _colab_userdata() -> Any:
    """google.colab.userdata (Colab Secrets); importable only inside Colab."""
    # pylint: disable-next=import-outside-toplevel,import-error,no-name-in-module
    from google.colab import userdata  # type: ignore

    return userdata


def get_key(name: str) -> Optional[str]:
    """Return the key from the environment or Colab Secrets, else None.

    A missing secret, or Secrets access that the learner has not granted,
    counts as "not set", never as an error.
    """
    value = os.environ.get(name, "").strip()
    if not value and in_colab():
        try:
            value = (_colab_userdata().get(name) or "").strip()
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            value = ""
    if value:
        register_secret(value)
        return value
    return None


def key_status(name: str) -> str:
    """'set' or 'not set' from the environment only (never shows the value)."""
    return "set" if os.environ.get(name, "").strip() else "not set"


def scrub(text: str) -> str:
    """Remove every known key value from `text`."""
    for name in KEY_NAMES:
        register_secret(os.environ.get(name, "").strip())
    for secret in sorted(_SEEN, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text
