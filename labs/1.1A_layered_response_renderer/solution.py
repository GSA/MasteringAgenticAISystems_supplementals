"""
Chapter 1.1A Lab: Layered Response Renderer (reference solution)

The Northbay Grants Copilot showed reviewers a full debug log under every
answer and "An error occurred" for every failure. This module decides what a
reviewer sees by default (Essential), what opens on request (Expanded), what
only a developer needs (Technical), and how each kind of failure is explained.

Run `python3 solution.py` to walk through the lab with a real model, or call
`report(llm)` for the analyst summary.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from session_data import (
    CONFIDENCE_BANDS,
    CONTEXT_WARN_AT,
    MAX_ATTEMPTS,
    MAX_ESSENTIAL_WORDS,
    ORDER,
    SESSION,
    SUCCESS_IDS,
    TECH_PATTERNS,
    Step,
    Turn,
    numbers_in,
    recorded_drafts,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

VIEWS = ("essential", "expanded", "technical")
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass
class ErrorCard:
    """What a reviewer sees for one failure, plus what a developer sees."""

    category: str  # transient, user_input, capability_limit, policy_violation
    title: str
    essential: str
    technical: str
    auto_retry: bool
    actions: list[str]


# ---------------------------------------------------------------------------
# Provided (the We Do section walks through these)
# ---------------------------------------------------------------------------


def band_of(pct: int) -> str:
    """The display band for a whole-number percentage."""
    return next(name for floor, name in CONFIDENCE_BANDS if pct >= floor)


def tool_line(step: Step) -> str:
    """One Technical-view line for a tool call."""
    args = ", ".join(f"{k}={v!r}" for k, v in sorted(step.params.items()))
    line = f"- {step.tool}({args}) -> {step.status} in {step.latency_ms} ms"
    return f"{line}; {step.detail}" if step.detail else line


def technical_block(err: dict) -> str:
    """The raw error, for the Technical view only."""
    lines = [f"- Error code: {err.get('code')}", f"- Tool: {err.get('tool')}"]
    if err.get("http_status") is not None:
        lines.append(f"- HTTP status: {err['http_status']}")
    lines += [
        f"- Exception: {err.get('exception')}",
        f"- Timestamp: {err.get('timestamp')}",
    ]
    if err.get("policy_id"):
        lines.append(f"- Policy: {err['policy_id']}")
    return "\n".join(lines)


def show_session(
    session: Optional[dict[str, Turn]] = None, order: Optional[list[str]] = None
) -> None:
    """Print the session as a table: ID, time, outcome, question."""
    session = session if session is not None else SESSION
    order = order if order is not None else ORDER
    print(f"{'ID':<4}{'Time':<7}{'Outcome':<10}Question")
    for tid in order:
        turn = session[tid]
        outcome = "failed" if turn.error else "answered"
        print(f"{tid:<4}{turn.time:<7}{outcome:<10}{turn.question}")


def dump_debug(turn: Turn) -> str:
    """What v1.0 printed under every answer: everything, answer last."""
    lines = [
        "Grants Copilot v1.0",
        f'Processing: "{turn.question}"',
        "[Full debug log:]",
    ]
    for step in turn.steps:
        args = json.dumps(step.params)
        lines.append(f"{step.tool}({args}) ... {step.latency_ms}ms [{step.status}]")
        if step.detail:
            lines.append(f"    {step.detail}")
    lines.append(f"Token count: {turn.tokens_in} in / {turn.tokens_out} out")
    if turn.confidence is not None:
        lines.append(f"Confidence calculation: {turn.confidence}")
    if turn.basis:
        lines.append(f"Basis: {turn.basis}")
    lines += [f"Evidence: {item}" for item in turn.evidence]
    if turn.refs:
        lines.append(f"Builds on: {', '.join(turn.refs)}")
    if turn.caveat:
        lines.append(f"Caveat: {turn.caveat}")
    if turn.error:
        lines.append(f"Error: {turn.error['exception']}")
    lines.append(f"Result: {turn.headline or 'An error occurred'}")
    return "\n".join(lines)


def context_strip(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    session: dict[str, Turn],
    order: list[str],
    current: str,
    context_used: int,
    context_limit: int,
    max_items: int = 5,
) -> str:
    """The last few exchanges with timestamps, plus a context-limit warning."""
    if not 3 <= max_items <= 5:
        raise ValueError("show the last 3 to 5 exchanges")
    end = order.index(current) + 1
    window = order[max(0, end - max_items) : end]
    lines = [f"**Recent conversation** (last {len(window)} of {end})"]
    for tid in window:
        turn = session[tid]
        if tid == current:
            lines.append(f"[{turn.time}] You: {turn.question} <- Current")
        else:
            lines.append(
                f"[{turn.time}] You: {turn.question} | Agent: {turn.reply_preview}"
            )
    used = context_used / context_limit
    if used >= CONTEXT_WARN_AT:
        lines.append(
            f"Context {round(used * 100)}% full: older messages may drop out of my "
            "memory soon. [Start Fresh] [Save Session]"
        )
    return "\n".join(lines)


def build_draft_prompt(
    turn: Turn, session: dict[str, Turn], scoped: bool = True
) -> str:
    """The prompt that asks a model for the Essential summary of an answered turn.

    scoped=False sends the whole turn record, the way v1.0 did. scoped=True
    sends only the facts a reviewer should see, plus rules.
    """
    if not scoped:
        return "Summarize this agent run for the user.\n" + json.dumps(
            asdict(turn), indent=1
        )
    pct = round((turn.confidence or 0) * 100)
    band = band_of(pct)
    rules = [
        "You write the short summary an agent shows a grants-office staff member "
        "by default.",
        "Rules:",
        "- Use plain language, under 60 words, with no headings or bullets.",
        "- Start with the answer.",
        '- Copy every figure exactly as written (for example "$48,500", not "$48.5K").',
        f'- State confidence exactly as "{band} ({pct}%)" with a short reason.',
        "- Mention the caveat in one sentence.",
        "- If the answer builds on earlier questions, say so briefly.",
        "- Never mention tools, systems, timings, retries, or technical terms.",
        "",
        "Facts:",
        f"- Question: {turn.question}",
        f"- Answer: {turn.headline}",
        f"- Confidence: {band} ({pct}%), based on {turn.basis}",
    ]
    if turn.alternative and band != "High":
        rules.append(f"- Safer option: {turn.alternative}")
    if turn.caveat:
        rules.append(f"- Caveat: {turn.caveat}")
    for ref in turn.refs:
        rules.append(
            f'- Builds on the earlier question "{session[ref].question}" '
            f"({session[ref].time})"
        )
    return "\n".join(rules + ["", "Summary:"])


def draft_essential(
    llm: Any,
    turn: Turn,
    session: dict[str, Turn],
    scoped: bool = True,
    cache: Optional[bool] = None,
) -> str:
    """Ask the model for an Essential summary (one call)."""
    return llm.generate(build_draft_prompt(turn, session, scoped), cache=cache).strip()


# ---------------------------------------------------------------------------
# TODO 1: confidence
# ---------------------------------------------------------------------------


def confidence_line(score: float, basis: str, alternative: Optional[str] = None) -> str:
    """Confidence as band label, matching percentage, reason, and safer option.

    - Raise ValueError if score is outside [0, 1] or basis is blank.
    - Round to a whole percent first, then pick the band from CONFIDENCE_BANDS,
      so the label and the number always agree.
    - Line 1: "Confidence: {band} ({pct}%), based on {basis}" (drop a trailing
      period from basis).
    - When the band is not High, add line 2: "Safer option: {alternative}", or
      "Safer option: Check the details before relying on this answer." when
      alternative is None. High never shows a safer option.
    """
    if not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1")
    if not basis.strip():
        raise ValueError("a confidence line needs a basis")
    pct = round(score * 100)
    band = band_of(pct)
    lines = [f"Confidence: {band} ({pct}%), based on {basis.strip().rstrip('.')}"]
    if band != "High":
        safer = alternative or "Check the details before relying on this answer."
        lines.append(f"Safer option: {safer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# TODO 2: progressive disclosure
# ---------------------------------------------------------------------------


def default_view(turn: Turn) -> str:
    """Which view opens by default: "expanded" if the turn failed or any step
    was retried or errored, else "essential". Never "technical"."""
    if turn.error or any(s.status in ("retried", "error") for s in turn.steps):
        return "expanded"
    return "essential"


def render_view(turn: Turn, view: str, session: dict[str, Turn]) -> str:
    """Render a turn as the Essential, Expanded, or Technical view.

    Views are cumulative: each deeper view is the previous view + "\\n\\n" +
    its own block. Raise ValueError for any other view name. Line formats are
    in lab.md, "Line formats for render_view".
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    if turn.error:
        essential = error_card(turn.error, turn.attempt).essential.split("\n")
    else:
        essential = [f"**Answer:** {turn.headline}"]
        essential += confidence_line(
            turn.confidence or 0, turn.basis, turn.alternative
        ).split("\n")
        if turn.caveat:
            essential.append(f"Note: {turn.caveat}")
        if turn.refs:
            refs = "; ".join(
                f'"{session[r].question}" ({session[r].time})' for r in turn.refs
            )
            essential.append(f"Builds on: {refs}")
        if turn.actions:
            essential.append("Actions: " + " ".join(f"[{a}]" for a in turn.actions))
    text = "\n".join(essential)
    if view == "essential":
        return text

    expanded = ["**What I tried:**" if turn.error else "**How I got this:**"]
    suffix = {"retried": " (needed a retry)", "error": " (did not complete)"}
    for i, step in enumerate(turn.steps, 1):
        expanded.append(f"{i}. {step.label}{suffix.get(step.status, '')}")
    if turn.evidence:
        expanded += ["**Evidence:**", *(f"- {item}" for item in turn.evidence)]
    text += "\n\n" + "\n".join(expanded)
    if view == "expanded":
        return text

    technical = ["**Technical details:**"]
    if turn.error:
        technical += technical_block(turn.error).split("\n")
    technical += [tool_line(step) for step in turn.steps]
    technical.append(f"- Tokens: {turn.tokens_in} in / {turn.tokens_out} out")
    return text + "\n\n" + "\n".join(technical)


# ---------------------------------------------------------------------------
# TODO 3: error communication
# ---------------------------------------------------------------------------


def error_card(
    err: dict, attempt: int = 1, max_attempts: int = MAX_ATTEMPTS
) -> ErrorCard:
    """Turn a structured tool error into a category-specific card.

    Classify in this order: policy_id -> policy_violation; unsupported ->
    capability_limit; 2+ candidates or missing_field -> user_input; retryable
    or a retryable http_status -> transient; anything else raises
    ValueError("unclassified error: the tool must emit a category signal").
    The essential text is the title in bold, the category's lines, then an
    "Actions:" line. It never shows code, exception, tool, timestamp,
    http_status, or policy_id; those go in `technical`. Exact wording: lab.md,
    "Error card wording".
    """
    action = err.get("user_action", "do that")
    retry = False
    if err.get("policy_id"):
        category, title = "policy_violation", "Request Blocked"
        lines = [
            f"I can't {action} without: {', '.join(err.get('requires', []))}.",
            f"Why: {err.get('policy_reason', '')}",
        ]
        actions = ["Request Approval", "Learn More"]
    elif err.get("unsupported"):
        category, title = "capability_limit", "Outside My Capabilities"
        lines = [
            f"I can't handle {err['unsupported']}.",
            f"I can help with: {', '.join(err.get('capabilities', []))}.",
            f"Suggested: {err.get('suggestion', '')}",
        ]
        actions = ["OK", "Ask Something Else"]
    elif len(err.get("candidates") or []) >= 2 or err.get("missing_field"):
        category, title = "user_input", "Need More Information"
        if len(err.get("candidates") or []) >= 2:
            found = err["candidates"]
            lines = [
                f'I found {len(found)} matches for "{err.get("query", "")}". '
                "Which one did you mean?"
            ]
            lines += [f"{i}. {c}" for i, c in enumerate(found, 1)]
            actions = [str(i) for i in range(1, len(found) + 1)]
        else:
            field = err["missing_field"]
            lines = [f"I need the {field} to {action}. {err.get('hint', '')}".rstrip()]
            actions = [f"Add {field}"]
    elif err.get("retryable") is True or err.get("http_status") in RETRYABLE_STATUS:
        category, title = "transient", "Temporary Issue"
        lines = [
            f"I couldn't {action} because a service is busy right now. "
            "This is usually temporary."
        ]
        retry = attempt < max_attempts
        if retry:
            lines.append(
                f"Automatically retrying... attempt {attempt + 1} of {max_attempts}."
            )
            actions = ["Cancel", "Skip This Step"]
        else:
            eta = err.get("eta_minutes")
            lines += [
                (
                    f"Expected fix: about {eta} minutes."
                    if eta
                    else "Expected fix: not known yet."
                ),
                "What you can do: try again later or skip this step.",
                "What we're doing: checking the service and logging the problem "
                "for support.",
            ]
            actions = ["Try Again", "Check Status"]
    else:
        raise ValueError("unclassified error: the tool must emit a category signal")
    essential = "\n".join(
        [f"**{title}**", *lines, "Actions: " + " ".join(f"[{a}]" for a in actions)]
    )
    return ErrorCard(category, title, essential, technical_block(err), retry, actions)


# ---------------------------------------------------------------------------
# TODO 4: guard a model-drafted summary
# ---------------------------------------------------------------------------


def check_essential(text: str, turn: Turn) -> list[str]:
    """Violations in a drafted Essential summary of an answered turn ([] = safe).

    Raise ValueError for a failed turn. Rules, in this order:
    1. "too long: {n} words > {MAX_ESSENTIAL_WORDS}"
    2. "technical leak: {match.lower()}" per distinct TECH_PATTERNS match
    3. "confidence mismatch: expected {band} ({pct}%)" unless the band word and
       the literal "{pct}%" both appear
    4. "unsupported number: {n}" per distinct number not in the turn's facts
    5. "missing headline figure: {n}" per headline number the text leaves out
    """
    if turn.error or turn.confidence is None:
        raise ValueError("check_essential only checks answered turns")
    violations = []
    words = len(text.split())
    if words > MAX_ESSENTIAL_WORDS:
        violations.append(f"too long: {words} words > {MAX_ESSENTIAL_WORDS}")
    leaks: list[str] = []
    for pattern in TECH_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if match.group(0).lower() not in leaks:
                leaks.append(match.group(0).lower())
    violations += [f"technical leak: {leak}" for leak in leaks]
    pct = round(turn.confidence * 100)
    band = band_of(pct)
    if not (re.search(rf"\b{band}\b", text, re.IGNORECASE) and f"{pct}%" in text):
        violations.append(f"confidence mismatch: expected {band} ({pct}%)")
    sources = [
        turn.question,
        turn.headline or "",
        turn.caveat or "",
        turn.basis,
        turn.alternative or "",
        str(pct),
    ]
    sources += [
        f"{ref.question} {ref.time}" for ref in map(SESSION.get, turn.refs) if ref
    ]
    facts = set(numbers_in(" ".join(sources)))
    found = numbers_in(text)
    violations += [
        f"unsupported number: {n}" for n in dict.fromkeys(found) if n not in facts
    ]
    violations += [
        f"missing headline figure: {n}"
        for n in dict.fromkeys(numbers_in(turn.headline or ""))
        if n not in set(found)
    ]
    return violations


# ---------------------------------------------------------------------------
# Provided: the guarded summary, the drafts table, and the analyst report
# ---------------------------------------------------------------------------


def essential_with_guard(
    llm: Any,
    turn: Turn,
    session: dict[str, Turn],
    scoped: bool = True,
    cache: Optional[bool] = None,
) -> dict:
    """Show the model's draft only if it passes check_essential; else the template."""
    draft = draft_essential(llm, turn, session, scoped, cache)
    violations = check_essential(draft, turn)
    if violations:
        shown, source = render_view(turn, "essential", session), "template"
    else:
        shown, source = draft, "model"
    return {"draft": draft, "violations": violations, "shown": shown, "source": source}


def compare_drafts(
    llm: Any, turns: tuple[str, ...] = SUCCESS_IDS, cache: bool = True
) -> list[dict]:
    """Naive versus scoped drafts for each answered turn, through the guard."""
    try:
        check_essential(render_view(SESSION["T1"], "essential", SESSION), SESSION["T1"])
    except NotImplementedError:
        print("TODO 2/4 not finished: compare_drafts skipped (no model calls made)")
        return []
    if llm is None:
        print("SKIP: no model backend, so there are no drafts to compare")
        return []
    print(
        f"{'Turn':<5}{'Prompt':<8}{'Words':>6}{'Viol.':>6}  {'Shown':<9}{'Guard':<6}"
        "First violation"
    )
    rows = []
    for tid in turns:
        turn = SESSION[tid]
        for scoped in (False, True):
            result = essential_with_guard(llm, turn, SESSION, scoped, cache)
            guard = "PASS" if not check_essential(result["shown"], turn) else "FAIL"
            first = result["violations"][0] if result["violations"] else "-"
            row = {
                "turn": tid,
                "prompt": "scoped" if scoped else "naive",
                "words": len(result["draft"].split()),
                "violations": len(result["violations"]),
                "shown": result["source"],
                "guard": guard,
                "first": first,
            }
            rows.append(row)
            print(
                f"{tid:<5}{row['prompt']:<8}{row['words']:>6}{row['violations']:>6}  "
                f"{row['shown']:<9}{guard:<6}{first}"
            )
    return rows


def _lines(text: str) -> int:
    return len([line for line in text.split("\n") if line.strip()])


def report(llm: Any = None) -> None:
    """The analyst summary: view sizes, error handling, and the drafts table."""
    print("View sizes (non-empty lines)")
    print(
        f"{'Turn':<5}{'Outcome':<10}{'v1.0':>5}  {'Default':<10}{'Essential':>10}"
        f"{'Expanded':>10}{'Technical':>10}"
    )
    for tid in ORDER:
        turn = SESSION[tid]
        try:
            default = default_view(turn)
            sizes = [_lines(render_view(turn, view, SESSION)) for view in VIEWS]
            cells = f"{default:<10}" + "".join(f"{n:>10}" for n in sizes)
        except NotImplementedError as exc:
            cells = str(exc)
        outcome = "failed" if turn.error else "answered"
        print(f"{tid:<5}{outcome:<10}{_lines(dump_debug(turn)):>5}  {cells}")
    print("\nError handling")
    print(f"{'Turn':<5}{'Category':<18}{'Auto-retry':<12}Actions")
    for tid in ORDER:
        turn = SESSION[tid]
        if not turn.error:
            continue
        try:
            card = error_card(turn.error, turn.attempt)
            retry = "yes" if card.auto_retry else "no"
            print(f"{tid:<5}{card.category:<18}{retry:<12}{', '.join(card.actions)}")
        except NotImplementedError as exc:
            print(f"{tid:<5}{exc}")
    print("\nModel drafts through the guard")
    compare_drafts(llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    print("We Do 1: the session, and what v1.0 printed for T2\n")
    show_session()
    dump = dump_debug(SESSION["T2"])
    print(f"\n{dump}\n({_lines(dump)} lines)\n")
    print("We Do 2: the conversation strip for T7\n")
    print(context_strip(SESSION, ORDER, "T7", context_used=27200, context_limit=32000))
    print("\nWe Do 3: two ways to ask a model for T7's summary\n")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=30, required=False)
    if llm is None:
        drafts = recorded_drafts()
        print("Recorded example (naive prompt):\n" + drafts["t7_naive_leaky"])
        print("\nRecorded example (scoped prompt):\n" + drafts["t7_scoped_clean"])
    else:
        for scoped in (False, True):
            name = "scoped" if scoped else "naive"
            print(
                f"{name} prompt:\n"
                f"{draft_essential(llm, SESSION['T7'], SESSION, scoped)}\n"
            )
    print()
    checks = [
        ("TODO 1", lambda: confidence_line(0.9, "a check")),
        ("TODO 2", lambda: render_view(SESSION["T1"], "essential", SESSION)),
        ("TODO 3", lambda: error_card(SESSION["T3"].error or {})),
        ("TODO 4", lambda: check_essential("x", SESSION["T1"])),
    ]
    done = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done:
        print()
        report(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
