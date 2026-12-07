"""JSON extraction, a small JSON-Schema validator, and generate_json's prompts."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, List, Optional, Union

from .errors import JSONError

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def _balanced_end(text: str, start: int) -> int:
    """Index just past the bracket that closes text[start], or -1."""
    stack = []
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return -1
            if not stack:
                return i + 1
    return -1


def extract_json(text: str) -> Union[dict, list]:
    """Return the first balanced {...} or [...] in `text` that parses as JSON.

    Tolerates ``` fences and prose around the JSON. Raises JSONError (with
    `.raw`) when nothing parses.
    """
    if not isinstance(text, str):
        raise JSONError("reply is not text", raw=repr(text))
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for chunk in candidates:
        stripped = chunk.strip()
        if stripped[:1] in ("{", "["):
            try:
                value = json.loads(stripped)
                if isinstance(value, (dict, list)):
                    return value
            except ValueError:
                pass
        for start, ch in enumerate(chunk):
            if ch not in "{[":
                continue
            end = _balanced_end(chunk, start)
            if end == -1:
                continue
            try:
                value = json.loads(chunk[start:end])
            except ValueError:
                continue
            if isinstance(value, (dict, list)):
                return value
    raise JSONError("no JSON object or array found in the reply", raw=text)


_TYPE_NAMES = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    dict: "object",
    type(None): "null",
}


def _type_name(value: Any) -> str:
    return _TYPE_NAMES.get(type(value), type(value).__name__)


def _is_type(value: Any, name: str) -> bool:
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
        or (isinstance(v, float) and v.is_integer()),
    }
    check = checks.get(name)
    return bool(check and check(value))


def _pointer(path: str) -> str:
    return path or "(root)"


_BOUNDS = (
    # (applies-to check, measure, low key, high key, low message, high message)
    (
        lambda v: isinstance(v, list),
        len,
        "minItems",
        "maxItems",
        "fewer than {limit} items",
        "more than {limit} items",
    ),
    (
        lambda v: isinstance(v, str),
        len,
        "minLength",
        "maxLength",
        "shorter than {limit} characters",
        "longer than {limit} characters",
    ),
    (
        lambda v: _is_type(v, "number"),
        lambda v: v,
        "minimum",
        "maximum",
        "{value} is below the minimum {limit}",
        "{value} is above the maximum {limit}",
    ),
)


def _bound_errors(obj: Any, schema: dict, where: str) -> List[str]:
    errors = []
    for applies, measure, low, high, low_msg, high_msg in _BOUNDS:
        if not applies(obj):
            continue
        size = measure(obj)
        if low in schema and size < schema[low]:
            errors.append(f"{where}: " + low_msg.format(limit=schema[low], value=obj))
        if high in schema and size > schema[high]:
            errors.append(f"{where}: " + high_msg.format(limit=schema[high], value=obj))
    return errors


def _object_errors(obj: dict, schema: dict, path: str) -> List[str]:
    errors = []
    props = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in obj:
            errors.append(f"{_pointer(path)}: missing required property {key!r}")
    for key, value in obj.items():
        sub = f"{path}/{key}"
        if key in props:
            errors.extend(validate(value, props[key], sub))
        elif schema.get("additionalProperties") is False:
            errors.append(f"{_pointer(sub)}: additional property not allowed")
    return errors


def validate(obj: Any, schema: dict, path: str = "") -> List[str]:
    """Validate `obj` against a JSON-Schema subset. Returns error messages.

    Supported: type (name or list), properties, required, additionalProperties
    (bool), items, enum, minItems/maxItems, minimum/maximum, minLength/maxLength.
    Other keywords are ignored. Never raises on bad input.
    """
    if not isinstance(schema, dict):
        return []
    where = _pointer(path)
    wanted = schema.get("type")
    if wanted is not None:
        names = wanted if isinstance(wanted, list) else [wanted]
        if not any(_is_type(obj, n) for n in names):
            expected = " or ".join(map(str, names))
            return [f"{where}: expected {expected}, got {_type_name(obj)}"]
    errors: List[str] = []
    if "enum" in schema and obj not in schema["enum"]:
        errors.append(f"{where}: {obj!r} is not one of {schema['enum']!r}")
    if isinstance(obj, dict):
        errors.extend(_object_errors(obj, schema, path))
    if isinstance(obj, list) and isinstance(schema.get("items"), dict):
        for i, value in enumerate(obj):
            errors.extend(validate(value, schema["items"], f"{path}/{i}"))
    errors.extend(_bound_errors(obj, schema, where))
    return errors


def json_prompt(prompt: str, schema: dict) -> str:
    """The prompt generate_json sends: the task plus a JSON-only instruction."""
    return (
        f"{prompt}\n\nReply with only one JSON value that matches this JSON Schema. "
        "No prose and no code fences.\n"
        f"Schema: {json.dumps(schema, sort_keys=True)}"
    )


def repair_prompt(prompt: str, raw: str, errors: List[str]) -> str:
    """The re-prompt after an invalid reply: original prompt, reply, and errors."""
    listed = "; ".join(errors) if errors else "no JSON found"
    return (
        f"{prompt}\n\nYour previous reply was:\n{raw}\n\n"
        f"It was not valid: {listed}. Reply again with only the corrected JSON."
    )


def check_json(raw: str, schema: dict) -> tuple:
    """(value, errors): parse and validate one reply without raising."""
    try:
        value = extract_json(raw)
    except JSONError:
        return None, ["no JSON object or array found in the reply"]
    return value, validate(value, schema)


def json_with_retries(
    send: Callable[[str, int], str],
    prompt: str,
    schema: dict,
    retries: int,
    on_invalid: Optional[Callable[[], None]] = None,
) -> Any:
    """The generate_json loop shared by LLM and ScriptedLLM.

    send(prompt_text, attempt) returns one reply. An invalid reply triggers
    on_invalid() (LLM drops it from the cache) and a re-prompt with the errors.
    """
    base = json_prompt(prompt, schema)
    current = base
    raw, errors = "", []
    for attempt in range(retries + 1):
        raw = send(current, attempt)
        value, errors = check_json(raw, schema)
        if not errors:
            return value
        if on_invalid is not None:
            on_invalid()
        current = repair_prompt(base, raw, errors)
    raise JSONError(
        f"no valid JSON after {retries + 1} attempt(s): {'; '.join(errors)}",
        raw=raw,
        errors=errors,
    )
