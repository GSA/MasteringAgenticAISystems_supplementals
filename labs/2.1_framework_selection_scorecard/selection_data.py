"""
Chapter 2.1 Lab: the scorecard data (provided; read it, don't edit it).

The fit matrix encodes the chapter's claims under one rule:

    2 = the chapter names the framework as a fit
    1 = it works with overhead or a workaround
    0 = it struggles, or the chapter does not address it

Every non-zero cell cites a sentence of the chapter. Change a cell only when you
can cite new evidence. Every project and organization here is fictional.
"""

from __future__ import annotations

from typing import Any, Optional

# Simplest first. This order breaks ties.
FRAMEWORKS = ["LangChain", "LangGraph", "CrewAI", "AutoGen", "Semantic Kernel"]
DIMENSIONS = ["control_flow", "state", "collaboration", "deployment"]
EQUAL_WEIGHTS: dict[str, float] = {dim: 1 for dim in DIMENSIONS}


def _row(lc: int, lg: int, cr: int, ag: int, sk: int) -> dict[str, int]:
    return dict(zip(FRAMEWORKS, (lc, lg, cr, ag, sk)))


# FIT[dimension][value][framework] -> 0, 1, or 2.   Columns: LC LG CrewAI AG SK
FIT: dict[str, dict[str, dict[str, int]]] = {
    "control_flow": {
        "linear": _row(2, 1, 1, 0, 0),
        "cyclic": _row(0, 2, 0, 1, 1),
        "conversational": _row(0, 0, 1, 2, 0),
        "hierarchical": _row(0, 0, 2, 1, 0),
    },
    "state": {
        "simple": _row(2, 0, 0, 0, 0),
        "structured_merge": _row(0, 2, 0, 1, 0),
        "conversational_context": _row(0, 0, 0, 2, 0),
        "task_chain": _row(0, 0, 2, 0, 0),
        "centralized": _row(0, 0, 0, 0, 2),
    },
    "collaboration": {
        "single": _row(2, 2, 0, 0, 0),
        "dialogue": _row(0, 0, 0, 2, 0),
        "role_hierarchy": _row(0, 0, 2, 0, 0),
        "many_capabilities": _row(0, 0, 0, 0, 2),
    },
    "deployment": {
        "focused": _row(2, 2, 0, 0, 0),
        "human_oversight": _row(0, 0, 0, 2, 0),
        "platform_enterprise": _row(0, 0, 0, 0, 2),
    },
}

# Chapter section names used in the citations.
_UNDERSTANDING = "Understanding Framework Architectures"
_MULTI = "Multi-Agent Frameworks"
_ENTERPRISE = "Enterprise Integration"
_DECISION = "Decision Framework"
_WORKED = "Worked Example"
_EX1, _EX2, _EX3 = (f"Contrastive Example {n}" for n in (1, 2, 3))
_STEP1, _STEP2, _STEP4, _STEP5 = (
    f"Making the Selection, Step {n}" for n in (1, 2, 4, 5)
)

# Verbatim chapter sentences that cover more than one cell.
_MULTI_AGENT_QUOTE = (
    "Evaluate AutoGen or CrewAI depending on whether coordination benefits from "
    "conversation or structure."
)
_SINGLE_QUOTE = (
    "Single-agent workflows favor LangChain or LangGraph depending on control "
    "flow complexity."
)
_FOCUSED_QUOTE = (
    "Focused agents benefit from framework simplicity—LangChain or LangGraph "
    "depending on complexity."
)

# FIT_SOURCES[(dimension, value, framework)] -> (section, verbatim quote)
FIT_SOURCES: dict[tuple[str, str, str], tuple[str, str]] = {
    ("control_flow", "linear", "LangChain"): (
        _STEP1,
        "Linear sequences without iteration → Favor LangChain.",
    ),
    ("control_flow", "linear", "LangGraph"): (
        _EX1,
        "This works but introduces unnecessary complexity.",
    ),
    ("control_flow", "linear", "CrewAI"): (
        _MULTI,
        "CrewAI's sequential and hierarchical processes work well when workflows "
        "follow predictable patterns with clear task dependencies",
    ),
    ("control_flow", "cyclic", "LangGraph"): (
        _STEP1,
        "Workflows with cycles, conditional branching, or complex state "
        "transformations → Consider LangGraph.",
    ),
    ("control_flow", "cyclic", "AutoGen"): (
        _MULTI,
        "The cycle continues through dialogue",
    ),
    ("control_flow", "cyclic", "Semantic Kernel"): (
        _ENTERPRISE,
        "enabling iterative refinement through intelligent plugin sequencing "
        "rather than explicit graph structure",
    ),
    ("control_flow", "conversational", "AutoGen"): (
        _DECISION,
        "Consider whether collaboration emerges through agent dialogue, pointing "
        "toward AutoGen.",
    ),
    ("control_flow", "conversational", "CrewAI"): (_STEP1, _MULTI_AGENT_QUOTE),
    ("control_flow", "hierarchical", "CrewAI"): (
        _DECISION,
        "Evaluate if structure mirrors organizational hierarchies with clear roles "
        "and task dependencies, indicating CrewAI.",
    ),
    ("control_flow", "hierarchical", "AutoGen"): (_STEP1, _MULTI_AGENT_QUOTE),
    ("state", "simple", "LangChain"): (
        _STEP2,
        "Simple conversation history fits LangChain's memory abstractions.",
    ),
    ("state", "structured_merge", "LangGraph"): (
        _STEP2,
        "Complex structured state with non-trivial merge logic requires "
        "LangGraph's explicit state schemas.",
    ),
    ("state", "structured_merge", "AutoGen"): (
        _WORKED,
        "You'd need custom state management on top of AutoGen's conversation "
        "model, reducing abstraction benefits.",
    ),
    ("state", "conversational_context", "AutoGen"): (
        _DECISION,
        "AutoGen's implicit message history per agent works when state consists "
        "primarily of conversational context.",
    ),
    ("state", "task_chain", "CrewAI"): (
        _DECISION,
        "CrewAI's task context inheritance supports sequential workflows where "
        "each task's output feeds the next.",
    ),
    ("state", "centralized", "Semantic Kernel"): (
        _DECISION,
        "Semantic Kernel's kernel context enables enterprise scenarios requiring "
        "centralized state management across numerous capabilities.",
    ),
    ("collaboration", "single", "LangChain"): (_DECISION, _SINGLE_QUOTE),
    ("collaboration", "single", "LangGraph"): (_DECISION, _SINGLE_QUOTE),
    ("collaboration", "dialogue", "AutoGen"): (
        _DECISION,
        "Workflows requiring flexible collaboration with dialogue-driven "
        "coordination suit AutoGen.",
    ),
    ("collaboration", "role_hierarchy", "CrewAI"): (
        _DECISION,
        "Scenarios with clear role-based specialization and hierarchical task "
        "delegation align with CrewAI.",
    ),
    ("collaboration", "many_capabilities", "Semantic Kernel"): (
        _DECISION,
        "Enterprise environments with numerous specialized capabilities requiring "
        "dynamic orchestration benefit from Semantic Kernel's plugin routing.",
    ),
    ("deployment", "focused", "LangChain"): (_STEP4, _FOCUSED_QUOTE),
    ("deployment", "focused", "LangGraph"): (_STEP4, _FOCUSED_QUOTE),
    ("deployment", "human_oversight", "AutoGen"): (
        _DECISION,
        "AutoGen suits scenarios with human oversight where conversational "
        "transparency aids debugging.",
    ),
    ("deployment", "platform_enterprise", "Semantic Kernel"): (
        _STEP4,
        "Agent ecosystems with many specialized capabilities requiring dynamic "
        "routing and enterprise integration lean toward Semantic Kernel.",
    ),
}

# A hard requirement removes frameworks before any scoring.
VETOES: dict[str, list[str]] = {"determinism_required": ["AutoGen"]}
VETO_SOURCES = {
    "determinism_required": (
        _STEP5,
        "Does your scenario require deterministic behavior for compliance, "
        "disfavoring AutoGen's non-determinism?",
    )
}
# Backs "LangChain before the rest". The order of CrewAI, AutoGen, and Semantic
# Kernel is a convention of this lab, not a claim of the chapter.
TIE_BREAK_SOURCE = (_EX1, "Start with LangChain for sequential workflows.")
# Why a revise loop needs structured state (used by spike.apply_evidence).
EVIDENCE_SOURCE = (_WORKED, "carry user feedback forward into refinement cycles")

MISMATCH_CODES = [
    "OVER_ENGINEERING",
    "UNNECESSARY_ABSTRACTION",
    "CYCLES_AS_WORKAROUNDS",
    "FORCED_ITERATION",
    "DETERMINISM_VIOLATION",
]

# MISMATCH_TEXT[code] -> (section, verbatim quote, one-line advice)
MISMATCH_TEXT: dict[str, tuple[str, str, str]] = {
    "OVER_ENGINEERING": (
        _EX1,
        "The team chose based on perceived sophistication rather than workflow "
        "requirements, creating technical debt through over-engineering.",
        "Start with a plain chain (compare the chapter's code_02 and code_03); "
        "add a graph when a loop is shown to be needed.",
    ),
    "UNNECESSARY_ABSTRACTION": (
        _ENTERPRISE,
        "represents unnecessary abstraction for single-purpose agents",
        "Use a lighter framework unless many capabilities really need routing.",
    ),
    "CYCLES_AS_WORKAROUNDS": (
        _UNDERSTANDING,
        "LangChain's linear execution model makes cycles feel like workarounds "
        "rather than first-class features.",
        "Make the revise loop explicit, with its state and an iteration limit.",
    ),
    "FORCED_ITERATION": (
        _EX2,
        "CrewAI's hierarchical process expects managers to delegate tasks to "
        "completion, not create iterative loops where the same task returns to the "
        "same agent multiple times.",
        "Put the generate-validate loop in a graph with a conditional edge back.",
    ),
    "DETERMINISM_VIOLATION": (
        _EX3,
        "Conversation-driven coordination introduces non-determinism violating "
        "regulatory requirements.",
        "Call fixed functions in a set order and keep a structured decision log.",
    ),
}

# Real-world project status. Not part of any score: the matrix follows the
# chapter. Checked against each project's own repository on the date below.
STATUS_AS_OF = "2026-12-07"
STATUS_NOTES = {
    "AutoGen": (
        "Microsoft has archived the AutoGen repository (no fixes or support), "
        "advises against production use, and names Microsoft Agent Framework as "
        "its successor."
    ),
    "Semantic Kernel": (
        "Microsoft names Microsoft Agent Framework as the successor to Semantic "
        "Kernel."
    ),
}


def _project(
    pid: str,
    name: str,
    summary: str,
    profile: tuple[str, str, str, str],
    proposed: str,
    determinism_required: bool = False,
    spike: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "id": pid,
        "name": name,
        "summary": summary,
        **dict(zip(DIMENSIONS, profile)),
        "determinism_required": determinism_required,
        "proposed": proposed,
        "spike": spike,
    }


PROJECTS: dict[str, dict[str, Any]] = {
    p["id"]: p
    for p in (
        _project(
            "P1",
            "Benefits FAQ Assistant",
            "Answers renewal questions from one published article.",
            ("linear", "simple", "single", "focused"),
            "LangGraph",
            spike="faq",
        ),
        _project(
            "P2",
            "Grant Research Assistant",
            "Searches reports, extracts findings, and revises the summary on staff "
            "feedback.",
            ("cyclic", "structured_merge", "single", "focused"),
            "Semantic Kernel",
        ),
        _project(
            "P3",
            "Permit Eligibility Screener",
            "Runs three fixed checks, then applies written rules; decisions are "
            "audited.",
            ("linear", "task_chain", "single", "focused"),
            "AutoGen",
            determinism_required=True,
        ),
        _project(
            "P4",
            "Public Comment Reply Reviewer",
            "Drafts replies, validates them, and revises until they meet the style "
            "standard.",
            ("cyclic", "structured_merge", "role_hierarchy", "focused"),
            "CrewAI",
        ),
        _project(
            "P5",
            "Agency Service Hub",
            "Routes requests to 30+ existing services; new capabilities are added "
            "monthly.",
            ("linear", "centralized", "many_capabilities", "platform_enterprise"),
            "Semantic Kernel",
        ),
        _project(
            "P6",
            "Outreach Content Team",
            "Researcher, writer, and editor roles produce a monthly bulletin.",
            ("hierarchical", "task_chain", "role_hierarchy", "focused"),
            "CrewAI",
        ),
        _project(
            "P7",
            "Policy Brainstorm Panel",
            "Agents debate options while staff watch and steer.",
            (
                "conversational",
                "conversational_context",
                "dialogue",
                "human_oversight",
            ),
            "AutoGen",
        ),
        _project(
            "P8",
            "Plain-Language Notice Rewriter",
            "Rewrites legal notices to plain-language rules.",
            ("linear", "simple", "single", "focused"),
            "LangChain",
            spike="notice",
        ),
    )
}

# One change at a time to equal weights ("weights") or to a profile ("profile").
WHAT_IFS: list[dict[str, Any]] = [
    {
        "id": "W1",
        "project": "P3",
        "change": "state weight 3",
        "weights": {"state": 3},
        "profile": {},
    },
    {
        "id": "W2",
        "project": "P5",
        "change": "control_flow weight 3",
        "weights": {"control_flow": 3},
        "profile": {},
    },
    {
        "id": "W3",
        "project": "P6",
        "change": "deployment weight 3",
        "weights": {"deployment": 3},
        "profile": {},
    },
    {
        "id": "W4",
        "project": "P7",
        "change": "determinism required",
        "weights": {},
        "profile": {"determinism_required": True},
    },
]
