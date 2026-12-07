"""Typed errors. Labs catch these instead of provider-specific exceptions."""

from __future__ import annotations

from typing import Optional


class LabkitError(Exception):
    """Base class for every labkit error."""


class BackendError(LabkitError):
    """A model backend failed. `.retryable` says whether a retry may help."""

    retryable = False

    def __init__(
        self, message: str, backend: str = "", retryable: Optional[bool] = None
    ):
        super().__init__(message)
        self.backend = backend
        if retryable is not None:
            self.retryable = retryable


class RateLimited(BackendError):
    """Quota or rate limit hit (HTTP 429)."""

    retryable = True


class BackendTimeout(BackendError):
    """The request timed out."""

    retryable = True


class BackendUnavailable(BackendError):
    """The backend could not be reached or returned a server error."""

    retryable = True


class AuthError(BackendError):
    """The key or login was rejected (HTTP 401/403)."""


class BadRequest(BackendError):
    """The backend rejected the request. `.param` names the bad parameter."""

    def __init__(self, message: str, backend: str = "", param: Optional[str] = None):
        super().__init__(message, backend)
        self.param = param


class JSONError(LabkitError):
    """No valid JSON in a model reply. `.raw` holds the reply text."""

    def __init__(self, message: str, raw: str = "", errors: Optional[list] = None):
        super().__init__(message)
        self.raw = raw
        self.errors = list(errors or [])


class BudgetExceeded(LabkitError):
    """More than twice the call budget was used."""


class NoBackend(LabkitError):
    """No backend satisfies the request. The message lists fixes."""


class CapabilityError(LabkitError):
    """The backend lacks a capability the call needs (tools, vision, top_p, ...)."""
