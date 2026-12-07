"""
Synthetic run logs for Lab 3.10 (provided: read it, don't edit it).

Everything here is made up: the Riverbend County Benefits Help Desk, its tasks,
the four agent configurations, the run logs, and the rate card. The prices are
fictional round numbers, not any provider's price list. There is no randomness:
generate() builds the same 144 runs every time.

A run is a dict: run_id, config, task_id, category, success, token_source, steps.
A step is a dict: i, kind ("tool", "answer" or "route"), model, in_tokens,
out_tokens, tool (or None), args, obs_tokens, uses (the earlier steps whose
results this step relied on). Every step is one model call.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

CATEGORIES = ("lookup", "eligibility", "summary")
PREFIX = {"lookup": "L", "eligibility": "E", "summary": "S"}
TASKS_PER_CATEGORY = 12

# FICTIONAL rate card, in US dollars. "live" is the hypothetical price used for
# the lab's own model calls (the same as "frontier"), even on a free backend.
PRICES: Dict[str, Any] = {
    "models": {
        "frontier": {"in_per_m": 2.00, "out_per_m": 8.00},
        "small": {"in_per_m": 0.10, "out_per_m": 0.40},
        "live": {"in_per_m": 2.00, "out_per_m": 8.00},
    },
    "tool_fees": {"get_household": 0.003, "get_income": 0.003, "check_appeals": 0.001},
}

# base: system prompt tokens; tooldesc: tool description tokens; think: output
# tokens of a tool step; answer: output tokens of the answer step; history:
# "full" resends every earlier step of the attempt, "last" only the previous one.
CONFIGS: Dict[str, Dict[str, Any]] = {
    "baseline": {"model": "frontier", "base": 600, "tooldesc": 1200,
                 "think": 220, "answer": 300, "history": "full"},
    "lean": {"model": "frontier", "base": 250, "tooldesc": 300,
             "think": 90, "answer": 150, "history": "full"},
    "pruned": {"model": "frontier", "base": 250, "tooldesc": 300,
               "think": 60, "answer": 100, "history": "last"},
    "small": {"model": "small", "base": 250, "tooldesc": 300,
              "think": 120, "answer": 150, "history": "full"},
}  # fmt: skip

# Per config and category: (tools in call order, steps the answer relied on).
TRAJECTORIES: Dict[str, Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]] = {
    "baseline": {
        "lookup": (("search_faq", "search_faq"), (1,)),
        "eligibility": (
            ("get_household", "get_income", "check_appeals", "get_rules", "get_income"),
            (1, 2, 4),
        ),
        "summary": (("get_document", "search_faq"), (1,)),
    },
    "lean": {
        "lookup": (("search_faq",), (1,)),
        "eligibility": (("get_household", "get_income", "get_rules"), (1, 2, 3)),
        "summary": (("get_document",), (1,)),
    },
    "pruned": {
        "lookup": (("search_faq",), (1,)),
        "eligibility": (("get_household", "get_income"), (1, 2)),
        "summary": (("get_document",), (1,)),
    },
    "small": {
        "lookup": (("search_faq",), (1,)),
        "eligibility": (
            ("get_household", "get_income", "get_income", "get_rules"),
            (1, 2, 4),
        ),
        "summary": (("get_document",), (1,)),
    },
}

# Task numbers k (1 to 12) that each config got wrong.
FAILURES: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "baseline": {"lookup": (), "eligibility": (7,), "summary": (5,)},
    "lean": {"lookup": (), "eligibility": (7,), "summary": (5,)},
    "pruned": {"lookup": (), "eligibility": (2, 4, 7, 9, 11), "summary": (3, 5, 8)},
    "small": {"lookup": (), "eligibility": (1, 5, 7, 11), "summary": (2, 5, 8, 10)},
}
# Eligibility tasks where "small" threw its first attempt away and started over.
SMALL_RETRIES = (1, 3, 5, 7, 9, 11)


def task_tokens(k: int) -> int:
    """Tokens in the text of task number k."""
    return 60 + 10 * (k % 4)


def _obs_tokens(tool: str, k: int, config: str) -> int:
    """Tokens a tool result adds to the history."""
    if tool == "get_document":
        full = 1500 + 100 * (k % 5)
        return min(full, 600) if config == "pruned" else full
    return {
        "search_faq": 120 + 20 * (k % 3),
        "get_household": 90,
        "get_income": 110,
        "get_rules": 160 + 10 * (k % 2),
        "check_appeals": 80,
    }[tool]


def _args(tool: str, task_id: str, k: int) -> Dict[str, str]:
    if tool == "search_faq":
        return {"question_id": task_id}
    if tool == "get_rules":
        return {"program": "FOOD-R" if k % 2 else "HEAT-R"}
    if tool == "get_document":
        return {"doc_id": f"D-{task_id}"}
    return {"case": task_id}


def _attempt(  # pylint: disable=too-many-locals
    config: str, category: str, k: int, offset: int
) -> List[Dict[str, Any]]:
    """One pass through the trajectory; step numbers start at offset + 1."""
    cfg = CONFIGS[config]
    tools, answer_uses = TRAJECTORIES[config][category]
    task_id = f"{PREFIX[category]}{k:02d}"
    fixed = cfg["base"] + cfg["tooldesc"] + task_tokens(k)
    history: List[int] = []  # tokens each earlier step added (output + result)
    steps: List[Dict[str, Any]] = []
    for n, tool in enumerate((*tools, None), start=1):
        context = sum(history) if cfg["history"] == "full" else sum(history[-1:])
        obs = _obs_tokens(tool, k, config) if tool else 0
        out = cfg["think"] if tool else cfg["answer"]
        if tool is None:
            uses = list(answer_uses)
        else:
            uses = [1, 2] if tool == "get_rules" else []
        steps.append(
            {
                "i": offset + n,
                "kind": "tool" if tool else "answer",
                "model": cfg["model"],
                "in_tokens": fixed + context,
                "out_tokens": out,
                "tool": tool,
                "args": _args(tool, task_id, k) if tool else {},
                "obs_tokens": obs,
                "uses": [offset + u for u in uses],
            }
        )
        history.append(out + obs)
    return steps


def generate() -> List[Dict[str, Any]]:
    """All 144 recorded runs: 4 configs x 3 categories x 12 tasks."""
    runs = []
    for config in CONFIGS:
        for category in CATEGORIES:
            for k in range(1, TASKS_PER_CATEGORY + 1):
                task_id = f"{PREFIX[category]}{k:02d}"
                steps = _attempt(config, category, k, 0)
                if config == "small" and category == "eligibility":
                    if k in SMALL_RETRIES:  # a second, fresh-context attempt
                        steps += _attempt(config, category, k, len(steps))
                runs.append(
                    {
                        "run_id": f"{config}-{task_id}",
                        "config": config,
                        "task_id": task_id,
                        "category": category,
                        "success": k not in FAILURES[config][category],
                        "token_source": "reported",
                        "steps": steps,
                    }
                )
    return runs


# What the router predicted for each task. It is wrong once: E11.
ROUTER_LOG = {
    f"{PREFIX[category]}{k:02d}": category
    for category in CATEGORIES
    for k in range(1, TASKS_PER_CATEGORY + 1)
}
ROUTER_LOG["E11"] = "lookup"
# Which recorded config handles each predicted category.
ROUTE = {"lookup": "small", "eligibility": "lean", "summary": "lean"}

BENCHMARK_MIX = {category: 1 / 3 for category in CATEGORIES}
PRODUCTION_MIX = {"lookup": 0.70, "eligibility": 0.20, "summary": 0.10}
ANNUAL_VOLUME = 1_200_000

# ---- The live part: one fact sheet, four questions, two answer styles. -------
LIVE_FACTS = (
    "Riverbend County Benefits Help Desk facts: A replacement benefit card costs "
    "$5. Heating assistance (HEAT-R) applications run November 1 to March 31. "
    "Renewals take 10 business days. Report an address change on Form RB-12. "
    "Office hours are Monday to Friday, 8:00 to 4:30. Appeals must be filed "
    "within 30 days of a notice."
)
LIVE_TASKS = (
    ("Q1", "How much does a replacement benefit card cost?", "$5"),
    ("Q2", "What is the last day to apply for heating assistance?", "March 31"),
    ("Q3", "Which form reports a new address?", "RB-12"),
    ("Q4", "How many days do I have to file an appeal?", "30"),
)
LIVE_STYLES = {
    "verbose": (
        "Think step by step. Explain your reasoning in detail, quoting the relevant "
        "facts, then give the final answer on its own last line starting with ANSWER:"
    ),
    "concise": "Reply with exactly one line that starts with ANSWER: and nothing else.",
}
