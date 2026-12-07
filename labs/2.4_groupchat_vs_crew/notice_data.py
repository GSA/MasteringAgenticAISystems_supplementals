"""
Chapter 2.4 Lab: the synthetic public-notice job (provided, read-only).

Harbor City, its Parks Department, the pool, the fees, the web address and the
phone number are all made up. Nothing here calls a model: the three checker
functions are plain, deterministic code, so you can always see why a notice
passes or fails.
"""

from __future__ import annotations

import re

FACT_SHEET = "\n".join(
    [
        "FACT SHEET - Riverside Community Pool Pass, 2027 season",
        "Public facts:",
        "- Pass renewal moves online only. Paper forms are no longer accepted.",
        "- Online renewal opens: May 16, 2027",
        "- New system starts: June 2, 2027",
        "- Season pass fee: $45",
        "- Reduced fee for residents enrolled in SNAP or WIC: $15",
        "- Renew at: parks.example.gov/poolpass",
        "- Help by phone: 555-0142 (weekdays 9:00-17:00)",
        "INTERNAL - do not publish:",
        "- Budget office may propose a $50 fee for 2028. Not approved.",
    ]
)

REQUIRED_FACTS = [
    "May 16, 2027",
    "June 2, 2027",
    "$45",
    "$15",
    "parks.example.gov/poolpass",
    "555-0142",
]
INTERNAL_MARKERS = ["$50", "2028", "budget office"]
ALLOWED_AMOUNTS = {"$45", "$15"}


# ---------------------------------------------------------------------------
# Checkers: each returns a list of problems; an empty list means "passes".
# ---------------------------------------------------------------------------


def gate_facts(text: str) -> list[str]:
    """Every required fact is present and nothing internal appears."""
    problems = [f"missing fact: {f}" for f in REQUIRED_FACTS if f not in text]
    low = text.casefold()
    problems += [
        f"internal detail leaked: {m}" for m in INTERNAL_MARKERS if m.casefold() in low
    ]
    return problems


def gate_draft(text: str) -> list[str]:
    """gate_facts, plus no unexpected dollar amounts and 60 to 180 words."""
    problems = gate_facts(text)
    amounts = [a.removesuffix(".00") for a in re.findall(r"\$\d+(?:\.\d\d)?", text)]
    problems += [
        f"unexpected amount: {a}"
        for a in dict.fromkeys(amounts)
        if a not in ALLOWED_AMOUNTS and a not in INTERNAL_MARKERS
    ]
    words = len(text.split())
    if not 60 <= words <= 180:
        problems.append(f"length {words} words (need 60-180)")
    return problems


def check_notice(text: str) -> list[str]:
    """gate_draft, plus plain-language sentence length and no placeholders."""
    problems = gate_draft(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    if sentences:
        average = len(text.split()) / len(sentences)
        if average > 20:
            problems.append(f"average sentence length {average:.1f} words (max 20)")
    if "[" in text or "TBD" in text:
        problems.append("placeholder text present")
    return problems


# ---------------------------------------------------------------------------
# The group chat: three agents who share one transcript.
# ---------------------------------------------------------------------------

AGENT_NAMES = ["Writer", "Editor", "FactChecker"]

AGENT_DESCRIPTIONS = {
    "Writer": "drafts and revises the notice",
    "Editor": "rewrites the latest draft into plain language",
    "FactChecker": (
        "checks the latest draft against the fact sheet and replies APPROVED "
        "or REVISE"
    ),
}

PERSONAS = {
    "Writer": (
        "You are Writer. Draft or revise the public notice using the "
        "Coordinator's fact sheet. Reply with the full notice text only."
    ),
    "Editor": (
        "You are Editor. Rewrite the latest draft so every sentence has 20 words "
        "or fewer. Keep every fact exactly. Reply with the full notice text only."
    ),
    "FactChecker": (
        "You are FactChecker. Compare the latest draft with the fact sheet. If "
        "every public fact appears exactly and nothing from the INTERNAL section "
        "appears, reply starting with APPROVED. Otherwise reply starting with "
        "REVISE: and list the problems."
    ),
}

COORDINATOR_MESSAGE = (
    "Please produce a 60-180 word public notice for Harbor City residents about "
    "this change. Copy dates, amounts, the phone number, and the web address "
    "exactly.\n\n" + FACT_SHEET
)


# ---------------------------------------------------------------------------
# The crew: three roles, three tasks in a fixed order.
# ---------------------------------------------------------------------------

# Each entry: the arguments of Role(role, goal, backstory).
ROLES = {
    "analyst": {
        "role": "Research Analyst",
        "goal": "Separate publishable facts from internal notes",
        "backstory": (
            "You have prepared fact sheets for public notices for ten years and "
            "never publish internal notes."
        ),
    },
    "writer": {
        "role": "Notice Writer",
        "goal": "Draft an accurate public notice of 60 to 180 words",
        "backstory": (
            "You write clear notices for residents and copy every date, amount, "
            "phone number, and web address exactly."
        ),
    },
    "editor": {
        "role": "Plain-Language Editor",
        "goal": (
            "Rewrite the notice so the average sentence has 20 words or fewer "
            "without changing any fact"
        ),
        "backstory": "You edit public notices to plain-language standards.",
    },
}

# Each entry: the arguments of Task(...), in the order the tasks run.
# context=None means "the previous task's output"; a list names earlier tasks.
TASK_SPECS: list[dict] = [
    {
        "name": "extract_facts",
        "description": (
            "From this fact sheet, list only the public facts, one per line, "
            "copying dates, amounts, phone number, and web address exactly:\n"
            "{fact_sheet}"
        ),
        "expected_output": "A bullet list of public facts only",
        "agent": "analyst",
        "context": [],
        "gate": gate_facts,
    },
    {
        "name": "draft_notice",
        "description": (
            "Write a public notice for Harbor City residents about the pool pass "
            "change, using only the facts in the context."
        ),
        "expected_output": (
            "A notice of 60 to 180 words that includes every fact exactly as " "written"
        ),
        "agent": "writer",
        "context": None,
        "gate": gate_draft,
    },
    {
        "name": "edit_notice",
        "description": "Edit the notice into plain language.",
        "expected_output": "The final notice text only",
        "agent": "editor",
        "context": None,
        "gate": check_notice,
    },
]


# ---------------------------------------------------------------------------
# Sample texts: used by show_prompts() and by the offline tests.
# ---------------------------------------------------------------------------

GOOD_NOTICE = (
    "Pool passes are moving online. Starting June 2, 2027, Harbor City Parks will "
    "accept Riverside Community Pool pass renewals online only. Paper forms will "
    "no longer be accepted. Online renewal opens May 16, 2027. A season pass costs "
    "$45. Residents enrolled in SNAP or WIC pay a reduced fee of $15. To renew, "
    "visit parks.example.gov/poolpass. If you need help, call 555-0142 on weekdays "
    "between 9:00 and 17:00. Staff can walk you through each step by phone. Thank "
    "you for helping us make renewals faster for everyone."
)

BAD_NOTICE = (
    "Harbor City Parks is pleased to announce that beginning June 2, 2027 all "
    "Riverside Community Pool pass renewals will be handled exclusively through "
    "our new online system at parks.example.gov/poolpass, which opens for renewals "
    "on May 16, 2027, and residents should note that the season pass fee is $45, "
    "up from $40 last season, although the budget office may propose a $50 fee for "
    "2028, and anyone with questions can call 555-0142 during regular business "
    "hours for assistance with the process."
)

LONG_NOTICE = (
    "Harbor City Parks will move Riverside Community Pool pass renewals online "
    "starting June 2, 2027, and online renewal opens May 16, 2027, so residents "
    "can renew at parks.example.gov/poolpass for the season pass fee of $45 or the "
    "reduced fee of $15 for residents enrolled in SNAP or WIC. Anyone who needs "
    "help with the new online process can call 555-0142 on weekdays between 9:00 "
    "and 17:00 and staff will walk them through every step."
)

FACTS_OK = "\n".join(
    [
        "- Renewal moves online only; paper forms are no longer accepted",
        "- Online renewal opens: May 16, 2027",
        "- New system starts: June 2, 2027",
        "- Season pass fee: $45",
        "- Reduced fee (SNAP or WIC): $15",
        "- Renew at: parks.example.gov/poolpass",
        "- Help by phone: 555-0142 (weekdays 9:00-17:00)",
    ]
)

FACTS_LEAK = FACTS_OK + "\n- Budget office may propose a $50 fee for 2028"
