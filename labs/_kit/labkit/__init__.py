"""labkit: one small model layer for every lab (Colab first; google.colab.ai default).

    import labkit
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    labkit.doctor()
    ...
    labkit.report()

See labs/_kit/README.md for the full API, backends, and key-safety rules.
"""

from . import adapters, testing, text
from .adapters import openai_compatible
from .core import LLM, report, usage
from .errors import (
    AuthError,
    BackendError,
    BackendTimeout,
    BackendUnavailable,
    BadRequest,
    BudgetExceeded,
    CapabilityError,
    JSONError,
    LabkitError,
    NoBackend,
    RateLimited,
)
from .jsonutil import extract_json, validate
from .selection import connect, doctor

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "AuthError",
    "BackendError",
    "BackendTimeout",
    "BackendUnavailable",
    "BadRequest",
    "BudgetExceeded",
    "CapabilityError",
    "JSONError",
    "LabkitError",
    "NoBackend",
    "RateLimited",
    "adapters",
    "connect",
    "doctor",
    "extract_json",
    "openai_compatible",
    "report",
    "testing",
    "text",
    "usage",
    "validate",
]
