"""
Provided for Lab 2.5 (read it, no need to edit it): a mini plugin kernel.

It has the kernel (a service container that registers plugins and runs their
functions), the three plugins, and the routing prompt. The names follow Semantic
Kernel's Python SDK: plugin-function, Auto / Required / NoneInvoke, and the
included_ / excluded_ filters. What your starter.py adds is the template renderer,
the advertising rules, and the router that enforces them.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, TypeVar

from permit_desk import CLEAR_DESCRIPTIONS, TEMPLATES, VAGUE_SPEC

VARIABLE = re.compile(r"\{\{\s*\$(\w+)\s*\}\}")  # {{$name}}
FILTER_KEYS = (
    "included_plugins",
    "excluded_plugins",
    "included_functions",
    "excluded_functions",
)
MODE_RULES = {
    "auto": "Choose the one function that best serves the request, or null if none "
    "fits.",
    "required": "You must choose exactly one function from the list.",
    "none": "Do not choose a function. Set function to null and say in one sentence "
    "which function you would use.",
}
REPLY_FORMAT = (
    'Reply with JSON only: {"function": "<a name from the list>" or null, '
    '"arguments": {<parameter>: <value>}, "answer": "<one sentence if function is '
    'null>"}'
)
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "function": {"type": ["string", "null"]},
        "arguments": {"type": "object"},
        "answer": {"type": "string"},
    },
    "required": ["function", "arguments"],
}
PICK_RETRIES = 1  # one JSON repair per routing decision: at most 2 model calls

F = TypeVar("F", bound=Callable[..., Any])


class TemplateError(ValueError):
    """A prompt template could not be filled."""


def template_variables(template: str) -> List[str]:
    """The variable names in a template, unique, in first-seen order."""
    return list(dict.fromkeys(VARIABLE.findall(template)))


def kernel_function(description: str, name: Optional[str] = None) -> Callable[[F], F]:
    """Mark a method as a native function and attach the metadata a model sees."""

    def mark(func: F) -> F:
        meta = {"name": name or func.__name__, "description": description}
        setattr(func, "_kf", meta)
        return func

    return mark


@dataclass(frozen=True)
class SemanticFunction:
    """A function that is a prompt template plus a model call."""

    name: str
    description: str
    template: str


@dataclass(frozen=True)
class KernelFunction:
    """One registered function. target is a bound method or a template string."""

    fqn: str  # fully qualified name: plugin-function
    plugin: str
    name: str
    kind: str  # "native" or "semantic"
    description: str
    params: tuple
    target: Any


class Kernel:
    """A service container that registers plugins and runs their functions."""

    def __init__(self, renderer: Callable[[str, Dict[str, Any]], str]):
        self.functions: Dict[str, KernelFunction] = {}
        self.audit: List[Dict[str, Any]] = []
        self._services: Dict[str, Any] = {}
        self._renderer = renderer

    def add_service(self, name: str, service: Any) -> None:
        self._services[name] = service

    def get_service(self, name: str) -> Any:
        if name not in self._services:
            raise KeyError(f"no service {name!r}; registered: {list(self._services)}")
        return self._services[name]

    def add_plugin(self, plugin: Any, plugin_name: str) -> None:
        """Register decorated methods (native) and SemanticFunction attributes."""
        for attribute in dir(plugin):
            member = getattr(plugin, attribute)
            if isinstance(member, SemanticFunction):
                params = template_variables(member.template)
                kind, meta, target = "semantic", vars(member), member.template
            elif hasattr(member, "_kf"):
                params = list(inspect.signature(member).parameters)
                kind, meta, target = "native", getattr(member, "_kf"), member
            else:
                continue
            fqn = f"{plugin_name}-{meta['name']}"
            if fqn in self.functions:
                raise ValueError(f"duplicate function {fqn}")
            if not meta["description"].strip():
                raise ValueError(f"{fqn} needs a description")
            self.functions[fqn] = KernelFunction(
                fqn,
                plugin_name,
                meta["name"],
                kind,
                meta["description"],
                tuple(params),
                target,
            )

    def invoke(self, fqn: str, /, **args: Any) -> Any:
        """Run one function. Every run, failed ones too, is written to .audit."""
        function = self.functions[fqn]
        entry = {"fqn": fqn, "kind": function.kind, "model_calls": 0, "ok": False}
        try:
            if function.kind == "native":
                result = function.target(**args)
            else:
                prompt = self._renderer(function.target, args)
                entry["model_calls"] = 1
                result = self.get_service("chat").generate(prompt)
            entry["ok"] = True
            return result
        finally:
            self.audit.append(entry)

    def catalog(self) -> List[KernelFunction]:
        return [self.functions[fqn] for fqn in sorted(self.functions)]


@dataclass(frozen=True)
class FunctionChoice:
    """What the model may see, and what the kernel may run."""

    mode: str  # "auto", "required", or "none"
    filters: Optional[Dict[str, List[str]]] = None

    @classmethod
    def auto(cls, filters: Optional[Dict[str, List[str]]] = None) -> FunctionChoice:
        return cls("auto", filters)

    @classmethod
    def required(cls, filters: Optional[Dict[str, List[str]]] = None) -> FunctionChoice:
        return cls("required", filters)

    @classmethod
    def none_invoke(
        cls, filters: Optional[Dict[str, List[str]]] = None
    ) -> FunctionChoice:
        return cls("none", filters)


@dataclass
class RouteResult:
    """What the model proposed and what the kernel did about it."""

    chosen: Optional[str]
    arguments: Any
    advertised: List[str]
    invoked: bool
    output: Any
    violation: Optional[str]


class PermitsPlugin:
    """Native lookups on permits."""

    def __init__(self, records: Any):
        self.records = records  # injected: the plugin never builds its own client

    @kernel_function(CLEAR_DESCRIPTIONS["permits-get_permit_status"])
    def get_permit_status(self, permit_id: str) -> Dict[str, str]:
        return self.records.status(permit_id)

    @kernel_function(CLEAR_DESCRIPTIONS["permits-get_fee_balance"])
    def get_fee_balance(self, permit_id: str) -> float:
        return self.records.fee(permit_id)


class InspectionsPlugin:
    """Native lookup on inspections."""

    def __init__(self, records: Any):
        self.records = records

    @kernel_function(CLEAR_DESCRIPTIONS["inspections-next_inspection_slot"])
    def next_inspection_slot(self, permit_id: str) -> str:
        return self.records.slot(permit_id)


class CommsPlugin:
    """Semantic functions: prompt templates, no code."""

    classify_urgency = SemanticFunction(
        "classify_urgency",
        CLEAR_DESCRIPTIONS["comms-classify_urgency"],
        TEMPLATES["classify_urgency"],
    )
    draft_reply = SemanticFunction(
        "draft_reply",
        CLEAR_DESCRIPTIONS["comms-draft_reply"],
        TEMPLATES["draft_reply"],
    )


class VaguePermitsPlugin:
    """The same three lookups under vague names. Only the metadata differs."""

    def __init__(self, records: Any):
        self.records = records

    @kernel_function(VAGUE_SPEC["get_permit_data"])
    def get_permit_data(self, permit_id: str) -> Dict[str, str]:
        return self.records.status(permit_id)

    @kernel_function(VAGUE_SPEC["get_permit_data_v2"])
    def get_permit_data_v2(self, permit_id: str) -> float:
        return self.records.fee(permit_id)

    @kernel_function(VAGUE_SPEC["fetch_permit"])
    def fetch_permit(self, permit_id: str) -> str:
        return self.records.slot(permit_id)


def print_catalog(kernel: Kernel) -> None:
    """Everything a routing model learns about the functions."""
    for f in kernel.catalog():
        print(f"{f.fqn}({', '.join(f.params)})  [{f.kind}]")
        print(f"    {f.description}")


def print_audit(kernel: Kernel) -> None:
    for entry in kernel.audit:
        outcome = "ok" if entry["ok"] else "FAILED"
        print(
            f"  audit: {entry['fqn']:<27} {entry['kind']:<8} "
            f"model calls {entry['model_calls']}  {outcome}"
        )


def build_routing_prompt(
    request: str, functions: List[KernelFunction], mode: str
) -> str:
    lines = ["You route requests for a county permit help desk to functions."]
    lines.append("Functions:")
    for f in sorted(functions, key=lambda item: item.fqn):
        lines.append(f"- {f.fqn}({', '.join(f.params)}): {f.description}")
    lines += [f"Rule: {MODE_RULES[mode]}", f"Request: {request}", REPLY_FORMAT]
    return "\n".join(lines)


def pick(
    llm: Any,
    request: str,
    functions: List[KernelFunction],
    mode: str,
    retries: int = PICK_RETRIES,
) -> Dict[str, Any]:
    """Ask the model for a decision. Raises labkit.JSONError if none is readable."""
    prompt = build_routing_prompt(request, functions, mode)
    return llm.generate_json(prompt, DECISION_SCHEMA, retries=retries)
