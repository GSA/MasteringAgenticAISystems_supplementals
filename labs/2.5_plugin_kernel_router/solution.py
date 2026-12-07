"""
Lab 2.5: route permit requests through a plugin kernel (reference solution).

The three TODO functions are render_template, advertise, and route. Everything
else is provided; the kernel and the plugins are in mini_kernel.py.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.join(HERE, "..", "_kit")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import labkit  # noqa: E402

from mini_kernel import (  # noqa: E402
    FILTER_KEYS,
    VARIABLE,
    CommsPlugin,
    FunctionChoice,
    InspectionsPlugin,
    Kernel,
    PermitsPlugin,
    RouteResult,
    TemplateError,
    VaguePermitsPlugin,
    pick,
    print_audit,
    print_catalog,
    template_variables,
)
from permit_desk import (  # noqa: E402
    MSG_URGENT,
    PERMITS,
    ROUTING_REQUESTS,
    TARGETS,
    WORKFLOW_REQUEST,
    RecordsClient,
)

__all__ = [
    "FILTER_KEYS",
    "VARIABLE",
    "FunctionChoice",
    "Kernel",
    "RouteResult",
    "TemplateError",
    "advertise",
    "build_kernel",
    "compare_descriptions",
    "demo",
    "print_catalog",
    "print_comparison",
    "render_template",
    "route",
    "template_variables",
]


# ---------------------------------------------------------------- your three TODOs


def render_template(template: str, args: Dict[str, Any]) -> str:
    """TODO 1: fill every {{$name}} in one pass.

    A str goes in as it is, a dict or list as JSON with sorted keys, anything else
    as str(value). Extra args are ignored. If variables are missing, raise
    TemplateError naming all of them, sorted and comma-separated.
    """
    missing = sorted(set(template_variables(template)) - set(args))
    if missing:
        raise TemplateError("missing template variables: " + ", ".join(missing))

    def fill(match: Any) -> str:
        value = args[match.group(1)]
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, sort_keys=True)
        return str(value)

    return VARIABLE.sub(fill, template)  # one pass: inserted text is never re-read


def advertise(kernel: Kernel, choice: FunctionChoice) -> List[str]:
    """TODO 2: return the sorted function names the model may see.

    Apply choice.filters (see FILTER_KEYS) to kernel.functions, plugin filters
    first. An empty list has no effect. Raise ValueError for a bad filter, or when
    a "required" choice is left with nothing. lab.md lists every rule.
    """
    filters = choice.filters or {}
    unknown = sorted(set(filters) - set(FILTER_KEYS))
    if unknown:
        raise ValueError(f"unknown filter key(s): {', '.join(unknown)}")
    for kind in ("plugins", "functions"):
        if filters.get(f"included_{kind}") and filters.get(f"excluded_{kind}"):
            raise ValueError(f"use included_{kind} or excluded_{kind}, not both")
    plugins = {function.plugin for function in kernel.functions.values()}
    for key, values in filters.items():
        for value in values:
            if key.endswith("_plugins") and value not in plugins:
                raise ValueError(f"unknown plugin {value!r}")
            if key.endswith("_functions") and value not in kernel.functions:
                raise ValueError(f"unknown function {value!r}: use plugin-function")
    names = sorted(kernel.functions)
    if filters.get("included_plugins"):
        wanted = filters["included_plugins"]
        names = [n for n in names if kernel.functions[n].plugin in wanted]
    banned = filters.get("excluded_plugins", [])
    names = [n for n in names if kernel.functions[n].plugin not in banned]
    if filters.get("included_functions"):
        names = [n for n in names if n in filters["included_functions"]]
    names = [n for n in names if n not in filters.get("excluded_functions", [])]
    if choice.mode == "required" and not names:
        raise ValueError("required behavior, but the filters advertise no function")
    return names


def route(
    kernel: Kernel, request: str, choice: FunctionChoice = FunctionChoice.auto()
) -> RouteResult:
    """TODO 3: let the model propose a function; run it only if the rules allow.

    Advertise, call pick() with the "chat" service, then apply the rules in
    lab.md in order. Always fill .advertised and .chosen.
    """
    names = advertise(kernel, choice)
    result = RouteResult(None, {}, names, False, None, None)
    offered = [kernel.functions[name] for name in names]
    try:
        decision = pick(kernel.get_service("chat"), request, offered, choice.mode)
    except labkit.JSONError as exc:
        result.violation = f"invalid JSON: {exc}"
        return result
    chosen = result.chosen = decision.get("function")
    result.arguments = decision.get("arguments", {})
    if choice.mode == "none" and chosen is not None:
        result.violation = f"none: model chose {chosen}; not invoked"
    elif choice.mode == "required" and chosen is None:
        result.violation = "required: no function chosen"
    elif chosen is None:
        result.output = decision.get("answer", "")
    elif chosen not in names:
        result.violation = f"not advertised: {chosen}"
    elif not isinstance(result.arguments, dict):
        result.violation = "invoke error: arguments must be a JSON object"
    else:
        try:
            result.output = kernel.invoke(chosen, **result.arguments)
            result.invoked = True
        except (KeyError, TypeError, ValueError) as exc:
            result.violation = f"invoke error: {exc}"
    return result


# ---------------------------------------------------------------- provided


def build_kernel(llm: Any, records: Any = None, catalog: str = "clear") -> Kernel:
    """Register the services, then the plugins. catalog is "clear" or "vague"."""
    if catalog not in ("clear", "vague"):
        raise ValueError(f"catalog must be 'clear' or 'vague', not {catalog!r}")
    if records is None:
        records = RecordsClient(PERMITS)
    kernel = Kernel(renderer=render_template)  # your TODO 1 renders every prompt
    kernel.add_service("chat", llm)
    kernel.add_service("records", records)
    if catalog == "clear":
        kernel.add_plugin(PermitsPlugin(records), "permits")
        kernel.add_plugin(InspectionsPlugin(records), "inspections")
    else:  # the vague plugin already covers the inspection lookup
        kernel.add_plugin(VaguePermitsPlugin(records), "permits")
    kernel.add_plugin(CommsPlugin(), "comms")
    return kernel


def compare_descriptions(llm: Any) -> Optional[Dict[str, Any]]:
    """Route R1 to R6 with each catalog (lookups only), then print the scores."""
    if llm is None:
        print("SKIP comparison: no model backend")
        return None
    rows: List[Dict[str, Any]] = [
        {"id": f"R{number}", "request": text, "needs": needs}
        for number, (text, needs) in enumerate(ROUTING_REQUESTS, 1)
    ]
    result: Dict[str, Any] = {"clear": 0, "vague": 0, "rows": rows}
    result["unreadable"] = {"clear": 0, "vague": 0}
    for catalog in ("clear", "vague"):
        kernel = build_kernel(llm, catalog=catalog)
        lookups = [f for f in kernel.catalog() if f.kind == "native"]
        offered = {f.fqn for f in lookups}
        for row in rows:
            try:  # no repair here: one call per request, and a bad reply is a miss
                decision = pick(llm, row["request"], lookups, "auto", retries=0)
                chosen = decision["function"] or "(no function)"
            except labkit.JSONError:
                chosen = "(unreadable reply)"
                result["unreadable"][catalog] += 1
            ok = chosen in offered and TARGETS[chosen] == row["needs"]
            row[catalog], row[f"{catalog}_ok"] = chosen, ok
            result[catalog] += ok
    print_comparison(result)
    return result


def print_comparison(result: Dict[str, Any]) -> None:
    """One row per request, with PASS or FAIL for each catalog."""
    print(f"{'Request':<8}{'Needs':<8}{'Clear catalog':<39}Vague catalog")
    for row in result["rows"]:
        cells = [
            f"{'PASS' if row[c + '_ok'] else 'FAIL'} {row[c]}"
            for c in ("clear", "vague")
        ]
        print(f"{row['id']:<8}{row['needs']:<8}{cells[0]:<39}{cells[1]}")
    print(f"Clear: {result['clear']}/6 · Vague: {result['vague']}/6")


def demo(llm: Any) -> None:
    """Part A: one request under three behaviors. Part B: a composed reply."""
    if llm is None:
        print("SKIP demo: no model backend")
        return
    try:
        request = ROUTING_REQUESTS[0][0]
        print(f"Part A: {request!r} under three choice behaviors")
        for label, choice in (
            ("Auto", FunctionChoice.auto()),
            ("Auto, comms only", FunctionChoice.auto({"included_plugins": ["comms"]})),
            ("NoneInvoke", FunctionChoice.none_invoke()),
        ):
            r = route(build_kernel(llm), request, choice)
            print(
                f"  {label:<17} advertised {len(r.advertised)} · chosen {r.chosen} · "
                f"invoked {'yes' if r.invoked else 'no'} · violation {r.violation}"
            )
        _demo_reply(llm)
    except NotImplementedError as exc:
        print(f"{exc}: not implemented")


def _demo_reply(llm: Any) -> None:
    print("Part B: one native lookup, then two semantic functions")
    kernel = build_kernel(llm)
    status_only = {"included_functions": ["permits-get_permit_status"]}
    found = route(kernel, WORKFLOW_REQUEST, FunctionChoice.required(status_only))
    if not found.invoked:
        print(f"  stopped: {found.violation}")
        return
    facts = found.output
    print(f"  facts from the records client: {json.dumps(facts, sort_keys=True)}")
    urgency = kernel.invoke("comms-classify_urgency", message=MSG_URGENT)
    print(f"  urgency (model text): {urgency}")
    reply = kernel.invoke(
        "comms-draft_reply",
        applicant=facts["applicant"],
        facts=facts,
        message=MSG_URGENT,
    )
    print(f"  draft reply (model text, not checked by code): {reply}")
    print_audit(kernel)
    inside = sum(entry["model_calls"] for entry in kernel.audit)
    print(f"  model calls: 1 routing decision + {inside} inside semantic functions")


class _NoModel:
    """Lets main() try route() without a model: it always proposes nothing."""

    def generate_json(self, *_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        return {"function": None, "arguments": {}}


def main() -> None:
    """Print the catalog, run the demo if a model exists, and list open TODOs."""
    print_catalog(build_kernel(None))
    demo(labkit.connect(needs={"text"}, call_budget=60, required=False))
    kernel = build_kernel(_NoModel())
    probes = (
        lambda: render_template("", {}),
        lambda: advertise(kernel, FunctionChoice.auto()),
        lambda: route(kernel, "probe"),
    )
    for number, probe in enumerate(probes, 1):
        try:
            probe()
        except NotImplementedError as exc:
            if str(exc) == f"TODO {number}":
                print(f"TODO {number}: not implemented")


if __name__ == "__main__":
    main()
