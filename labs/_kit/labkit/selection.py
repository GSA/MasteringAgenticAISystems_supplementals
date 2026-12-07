"""Backend detection, ranking, connect() and doctor()."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
from typing import Any, Dict, Iterable, List, Optional

from .backends import ALL_CAPS, AUTO_ORDER, BACKENDS, ClaudeCode
from .core import LLM, Meter
from .errors import NoBackend
from .keys import KEY_NAMES, in_colab, key_status

_LAST: Dict[str, Any] = {}


def _check_needs(needs: Iterable[str]) -> set:
    wanted = set(needs)
    unknown = wanted - set(ALL_CAPS)
    if unknown:
        raise ValueError(
            f"unknown needs {sorted(unknown)}; choose from {list(ALL_CAPS)}"
        )
    return wanted


def _order(prefer: str) -> List[str]:
    if prefer == "auto":
        return list(AUTO_ORDER)
    if prefer == "private":
        return ["ollama"]
    if prefer in BACKENDS:
        return [prefer] + [n for n in AUTO_ORDER if n != prefer]
    raise ValueError(f"prefer must be 'auto', 'private', or one of {list(BACKENDS)}")


def select(
    needs: Iterable[str] = ("text",),
    call_budget: int = 40,
    prefer: str = "auto",
    stop_early: bool = True,
) -> Dict[str, Any]:
    """Rank backends. Returns {"choice", "rows", "warnings", "fixes"}."""
    wanted = _check_needs(needs)
    rows: List[tuple] = []
    warnings: List[str] = []
    fixes: List[str] = []
    forced = os.environ.get("LAB_LLM", "").strip()
    if forced:
        if forced not in BACKENDS:
            raise NoBackend(
                f"LAB_LLM={forced!r} is not a labkit backend: {list(BACKENDS)}"
            )
        cls = BACKENDS[forced]
        missing = wanted - cls.SUPPORTS
        ok, reason = cls.detect()
        if missing or not ok:
            why = f"lacks {sorted(missing)}" if missing else reason
            raise NoBackend(f"LAB_LLM={forced} cannot be used: {why}. {cls.fix()}")
        rows.append((forced, "chosen", f"forced by LAB_LLM; {reason}"))
        return {"choice": forced, "rows": rows, "warnings": warnings, "fixes": fixes}

    choice: Optional[str] = None
    for name in _order(prefer):
        cls = BACKENDS[name]
        if choice and stop_early:
            rows.append((name, "not checked", "a higher-ranked backend was chosen"))
            continue
        missing = wanted - cls.SUPPORTS
        if missing:
            rows.append((name, "skipped", f"lacks {sorted(missing)}"))
            continue
        if name == ClaudeCode.name and ("agent" not in wanted or call_budget > 40):
            reason = (
                "only for needs={'agent'}" if "agent" not in wanted else "budget > 40"
            )
            rows.append((name, "skipped", reason))
            continue
        ok, reason = cls.detect()
        if ok and choice is None:
            choice = name
            rows.append((name, "chosen", reason))
        elif ok:
            rows.append((name, "available", reason))
        else:
            rows.append((name, "unavailable", reason))
            if cls.fix():
                fixes.append(f"{name}: {cls.fix()}")

    if prefer in BACKENDS and choice != prefer:
        warnings.append(
            f"prefer={prefer!r} is not usable here; fell back to the auto order"
        )
    if "temperature" in wanted and in_colab() and choice is None:
        fixes.insert(
            0,
            "This lab needs temperature, which plain colab_ai cannot set. Add a free "
            "GEMINI_API_KEY in Colab Secrets (key icon, left sidebar).",
        )
    if os.environ.get("ANTHROPIC_API_KEY") and shutil.which("claude"):
        warnings.append(
            "ANTHROPIC_API_KEY is set and the claude CLI is installed: claude -p may "
            "bill the API key instead of your subscription. Unset the key to use the "
            "subscription."
        )
    return {"choice": choice, "rows": rows, "warnings": warnings, "fixes": fixes}


def connect(
    needs: Iterable[str] = ("text",),
    call_budget: int = 40,
    prefer: str = "auto",
    required: bool = True,
    _cache: Optional[bool] = None,
) -> Optional[LLM]:
    """Pick the best available backend and return an LLM (see README)."""
    wanted = _check_needs(needs)
    result = select(wanted, call_budget, prefer)
    _LAST.update(needs=wanted, call_budget=call_budget, prefer=prefer, result=result)
    for w in result["warnings"]:
        print(f"labkit warning: {w}")
    if result["choice"] is None:
        fixes = (
            "\n".join(f"  - {f}" for f in result["fixes"]) or "  - run labkit.doctor()"
        )
        message = f"No model backend fits needs={sorted(wanted)}. Fixes:\n{fixes}"
        if required:
            raise NoBackend(message)
        print(f"SKIP: {message}\nModel cells will be skipped; offline parts still run.")
        return None
    backend = BACKENDS[result["choice"]]()
    llm = LLM(backend, Meter(backend.name, call_budget), default_cache=_cache)
    shown = backend.model or "default model"
    print(f"labkit: using {backend.name}/{shown} · call budget {call_budget}")
    return llm


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def doctor() -> None:
    """Print the environment, the candidates, the choice, reasons, and fixes."""
    needs = _LAST.get("needs", {"text"})
    budget = _LAST.get("call_budget", 40)
    prefer = _LAST.get("prefer", "auto")
    result = _LAST.get("result") or select(needs, budget, prefer)
    print("labkit doctor")
    print(
        f"  environment: {'Colab' if in_colab() else 'local'} · Python "
        f"{platform.python_version()} · openai {_version('openai')}"
    )
    keys = " · ".join(f"{k} {key_status(k)}" for k in KEY_NAMES)
    print(f"  keys (environment only; Colab Secrets are read when needed): {keys}")
    print(f"  request: needs={sorted(needs)} · call budget {budget} · prefer={prefer}")
    for name, status, reason in result["rows"]:
        print(f"    {name:<13} {status:<12} {reason}")
    print(f"  choice: {result['choice'] or 'none'}")
    for w in result["warnings"]:
        print(f"  warning: {w}")
    if result["choice"] is None:
        for f in result["fixes"]:
            print(f"  fix: {f}")
