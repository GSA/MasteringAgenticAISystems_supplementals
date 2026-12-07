"""
A small lint for the lab's evaluation workflow (provided; you do not edit this).

Six rules, W1-W6. It reads lines and indentation, not full YAML, so it needs no
third-party parser. That is enough for the workflow in ci/, and only for it: a
real repository should use a real workflow linter.
"""

from __future__ import annotations

import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_NEEDED_PATHS = ("agent/**", "prompts/**", "eval/**")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _clean(text: str) -> list[str]:
    """Non-blank lines without comments, so a commented-out fix does not count."""
    lines = [re.sub(r"(^|\s)#.*$", "", line).rstrip() for line in text.splitlines()]
    return [line for line in lines if line]


def _steps(lines: list[str]) -> tuple[list[list[str]], list[str]]:
    """(one block of lines per step, every line outside the steps)."""
    steps: list[list[str]] = []
    other: list[str] = []
    key_indent, item_indent = None, None
    for line in lines:
        if line.strip() == "steps:":
            key_indent, item_indent = _indent(line), None
            continue
        if key_indent is not None:
            starts_item = line.lstrip().startswith("- ")
            if item_indent is None and starts_item:
                item_indent = _indent(line)
            if starts_item and _indent(line) == item_indent:
                steps.append([line.replace("- ", "  ", 1)])
                continue
            if item_indent is not None and _indent(line) > item_indent:
                steps[-1].append(line)
                continue
            key_indent = None
        other.append(line)
    return steps, other


def _value(step: list[str], key: str) -> str:
    """A step's own `key:` value, including the lines nested under it."""
    top = _indent(step[0])
    for i, line in enumerate(step):
        match = re.match(rf"\s*{key}\s*:(.*)$", line)
        if match and _indent(line) == top:
            nested, start = [], i + 1
            for later in step[start:]:
                if _indent(later) <= top:
                    break
                nested.append(later.strip())
            return " ".join([match[1].strip(), *nested]).strip()
    return ""


def _paths(lines: list[str]) -> set[str]:
    """The items of the `paths:` list."""
    items: set[str] = set()
    key_indent = None
    for line in lines:
        stripped = line.strip()
        if stripped == "paths:":
            key_indent = _indent(line)
        elif key_indent is not None:
            if not stripped.startswith("- ") or _indent(line) < key_indent:
                key_indent = None
            else:
                items.add(stripped[2:].strip().strip("'\""))
    return items


def _runs_regardless(condition: str) -> bool:
    """True for always(), or ${{ !cancelled() }} (YAML needs `!` wrapped)."""
    value = condition.strip()
    quoted = value[:1] in ("'", '"')
    if quoted:
        value = value[1:-1].strip()
    wrapped = value.startswith("${{") and value.endswith("}}")
    if wrapped:
        value = value[3:-2]
    value = value.replace(" ", "")
    return value == "always()" or (value == "!cancelled()" and (quoted or wrapped))


def _swallows(lines: list[str]) -> bool:
    """True if these lines would turn a failing command into a passing check."""
    text = "\n".join(lines)
    return bool(
        re.search(r"continue-on-error\s*:\s*(?!false\b)\S", text)
        or re.search(r"\|\|\s*(true\b|:|echo\b|exit 0\b)", text)
    )


def lint_workflow(path: str) -> list[tuple[str, bool, str]]:
    """[(rule, ok, what the rule asks)]. Relative paths start at the lab folder."""
    lines = _clean((_HERE / path).read_text(encoding="utf-8"))
    steps, other = _steps(lines)
    gate = [s for s in steps if "run_gate.py" in _value(s, "run")]
    comment = [s for s in steps if "gh pr comment" in _value(s, "run")]
    missing = [p for p in _NEEDED_PATHS if p not in _paths(lines)]
    results = [
        (
            "W1",
            any(re.match(r"\s*pull_request\s*:", line) for line in lines),
            "runs on pull_request",
        ),
        (
            "W2",
            not missing,
            "paths lists agent/**, prompts/**, eval/**"
            + (f" (missing: {', '.join(missing)})" if missing else ""),
        ),
        (
            "W3",
            any(re.match(r"\s*pull-requests\s*:\s*write\s*$", x) for x in lines),
            "grants pull-requests: write, so the comment can post",
        ),
        (
            "W4",
            bool(gate) and not _swallows(other + [x for s in gate for x in s]),
            "runs run_gate.py and lets its exit code fail the check",
        ),
        (
            "W5",
            bool(comment) and all(_runs_regardless(_value(s, "if")) for s in comment),
            "the comment step has if: always(), so it runs after a failed gate",
        ),
        (
            "W6",
            bool(comment)
            and all(
                re.search(r"(--body-file|\s-F)[\s=]", _value(s, "run")) for s in comment
            ),
            "the comment step posts a file with --body-file",
        ),
    ]
    return results


def print_lint(path: str) -> None:
    print(f"Workflow lint: {path}")
    for rule, ok, detail in lint_workflow(path):
        print(f"  {rule} {'PASS' if ok else 'FAIL'}  {detail}")
