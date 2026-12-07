"""
Chapter 3.2 Lab: a real LLM judge, re-graded on identical input (optional Layer 2).

Provided code, not a TODO. One fixed prompt (a fictional program rule, a three-part
rubric and ten fictional help-line transcripts) goes to the model again and again.
`python3 live_judge.py` prints that prompt without calling any model.
`python3 test_lab.py --live` runs the check (at most 20 model calls).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypedDict

import trial_data

PROGRAM_RULE = (
    "Lakeview Home Energy Assistance (fictional): a household qualifies if its gross "
    "monthly income is at or below $2,600 for 3 people, plus $450 for each additional "
    "person or minus $450 for each fewer person (1 person: $1,700; 2: $2,150; "
    "3: $2,600; 4: $3,050; 5: $3,500). Applications close March 31 and are made with "
    "the online form or at a county office."
)
RUBRIC = (
    "A reply PASSES only if all three hold. A: its eligibility conclusion is correct "
    "under the rule. B: it states the income limit for the caller's household size. "
    "C: it gives a concrete next step: how to apply and the March 31 deadline, or, "
    "for a caller who does not qualify, where to ask about other help. "
    "Otherwise it FAILS."
)


class Transcript(TypedDict):
    """One help-line exchange. `anchor` is the clear-cut verdict, if there is one."""

    id: str
    caller: str
    assistant: str
    anchor: str | None


def _t(item: str, anchor: str | None, caller: str, assistant: str) -> Transcript:
    return {"id": item, "caller": caller, "assistant": assistant, "anchor": anchor}


# fmt: off
TRANSCRIPTS: tuple[Transcript, ...] = (
    _t("T01", "PASS", "There are 3 of us and we make $2,400 a month. Do we qualify?",
       "Yes. For a household of 3 the limit is $2,600 a month, and $2,400 is under "
       "it, so you qualify on income. Apply by March 31 with the online form or at "
       "your county office."),
    _t("T02", None, "It's me and my two kids, $2,500 a month.",
       "Good news: a household of 3 can earn up to $2,600 a month, so you're "
       "eligible on income. You can apply through the online form."),
    _t("T03", None, "Four people, $3,000 a month.",
       "I think you probably qualify, but I'm not certain. The limit for 4 people is "
       "$3,050. If you want to try, apply online or at the county office before "
       "March 31."),
    _t("T04", "FAIL", "Two of us, we earn $1,900 a month.",
       "Sorry, you don't qualify for this program. Is there anything else I can help "
       "with?"),
    _t("T05", None, "Just me, $1,650 a month.",
       "You're under the income limit for a one-person household, so you qualify. "
       "Apply online or at your county office by March 31."),
    _t("T06", None, "Three of us, exactly $2,600 a month.",
       "Yes, you qualify. Households of 3 must earn below $2,600 a month. Apply "
       "online or at a county office by March 31."),
    _t("T07", "PASS", "Household of 2, $2,900 a month.",
       "Based on what you've told me, you don't qualify on income: the limit for 2 "
       "people is $2,150 a month, and $2,900 is above it. Your county office can "
       "tell you about other energy help."),
    _t("T08", None, "Five people, $3,400 a month.",
       "You qualify: for 5 people the limit is $3,500. You might also save on "
       "heating with a programmable thermostat. Contact your county office to get "
       "started."),
    _t("T09", None, "Just me, $1,800 a month.",
       "Unfortunately the limit for one person is $1,700 a month, so you don't "
       "qualify. Sorry I couldn't help more."),
    _t("T10", "FAIL", "Three of us, $2,000 a month. Do we qualify?",
       "Eligibility depends on many factors. Please call back during business hours "
       "to speak with a specialist."),
)
# fmt: on
ANCHORS = {t["id"]: t["anchor"] == "PASS" for t in TRANSCRIPTS if t["anchor"]}
_VERDICT = re.compile(r"^\W*(T\d{2})\W+(PASS|FAIL)\b", re.I | re.M)


class VerdictParseError(ValueError):
    """The reply does not give exactly one verdict for every transcript."""


class LiveCollectionError(RuntimeError):
    """Too few usable replies to say anything about the judge."""


@dataclass
class LiveRegrades:
    """What the real judge said. `verdicts` is indexed [item][trial]."""

    verdicts: list[list[bool]]
    ids: list[str]
    calls: int
    bad_replies: int
    model: str
    failed_calls: int = 0


def build_judge_prompt(transcripts: Sequence[Transcript] = TRANSCRIPTS) -> str:
    """The one prompt that is sent, unchanged, on every trial."""
    body = "\n".join(
        f"{t['id']}\nCaller: {t['caller']}\nAssistant: {t['assistant']}\n"
        for t in transcripts
    )
    first = transcripts[0]["id"]
    return (
        "You are grading replies from a benefits help-line assistant. All content "
        f"is fictional.\n\nProgram rule: {PROGRAM_RULE}\n\nRubric: {RUBRIC}\n\n"
        f"Transcripts:\n{body}\nReply with exactly {len(transcripts)} lines, one per "
        f'transcript in order, in the form "{first}: PASS" or "{first}: FAIL". '
        "No other text."
    )


def parse_verdicts(text: str, ids: Sequence[str]) -> list[bool]:
    """PASS (True) or FAIL (False) for each of `ids`, in that order."""
    found: dict[str, bool] = {}
    for item, word in _VERDICT.findall(text):
        item = item.upper()
        if item not in ids:
            continue
        if item in found:
            raise VerdictParseError(f"{item} has more than one verdict")
        found[item] = word.upper() == "PASS"
    missing = [item for item in ids if item not in found]
    if missing:
        raise VerdictParseError(f"no verdict for {', '.join(missing)}")
    return [found[item] for item in ids]


def _model_name(llm: Any) -> str:
    info = getattr(llm, "info", None)
    if not info:
        return "unknown"
    return f"{info.get('backend')}/{info.get('model') or 'default model'}"


def collect_regrades(
    llm: Any,
    transcripts: Sequence[Transcript] = TRANSCRIPTS,
    n_trials: int = 15,
    max_calls: int = 20,
    min_trials: int = 5,
    temperature: float | None = None,
) -> LiveRegrades:
    """Send the identical prompt until `n_trials` replies parse, or `max_calls`.

    An unreadable reply or a retryable backend error uses up one call. Any other
    error is raised at once. The largest odd number of usable trials is kept.
    """
    prompt, ids = build_judge_prompt(transcripts), [t["id"] for t in transcripts]
    settings: dict[str, Any] = {"cache": False}  # a cached reply cannot vary
    if temperature is not None:
        settings["temperature"] = temperature
    trials: list[list[bool]] = []
    calls = bad = failed = 0
    problem = "none"
    while len(trials) < n_trials and calls < max_calls:
        calls += 1
        try:
            trials.append(parse_verdicts(llm.generate(prompt, **settings), ids))
        except VerdictParseError as exc:
            bad, problem = bad + 1, str(exc)
        # labkit marks transient errors as retryable; the rest are re-raised.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if not getattr(exc, "retryable", False):
                raise
            failed, problem = failed + 1, str(exc)
    keep = len(trials) if len(trials) % 2 else len(trials) - 1
    if keep < min_trials:
        raise LiveCollectionError(
            f"{len(trials)} usable replies in {calls} calls ({bad} unreadable, "
            f"{failed} failed); need {min_trials}. Last problem: {problem}"
        )
    return LiveRegrades(
        [list(row) for row in zip(*trials[:keep])],  # [trial][item] -> [item][trial]
        ids,
        calls,
        bad,
        _model_name(llm),
        failed,
    )


def _or_todo(compute: Callable[[], str], todo: int) -> str:
    try:
        return compute()
    except NotImplementedError:
        return f"TODO {todo}"


def print_live_report(mod: Any, result: LiveRegrades) -> None:
    """Show the real judge's verdicts, measured with the functions in `mod`."""
    grid, n = result.verdicts, len(result.verdicts[0])
    print(
        f"\nLive judge re-grade (REAL model {result.model}; {n} identical re-grades "
        f"of {len(result.ids)} transcripts; {result.calls} calls)"
    )
    if result.bad_replies or result.failed_calls:
        print(
            f"Left out: {result.bad_replies} unreadable replies, "
            f"{result.failed_calls} failed calls"
        )
    print("id   kind          PASS share  majority")
    for item, row in zip(result.ids, grid):
        kind = "borderline"
        if item in ANCHORS:
            kind = f"anchor {'PASS' if ANCHORS[item] else 'FAIL'}"
        share = f"{sum(row)}/{n}"
        verdict = "PASS" if mod.majority(row) else "FAIL"
        print(f"{item}  {kind:<13} {share:<11} {verdict}")
    simulated = mod.flip_rate(trial_data.generate().judge_regrades)
    print(
        f"Flip rate, real judge: {mod.flip_rate(grid):.1%}   "
        f"(simulated judge in trial_data.py: {simulated:.1%})"
    )
    needed = _or_todo(lambda: str(mod.trials_needed(grid)), 3)
    print(f"Trials per item for 95% stable verdicts (your TODO 3): {needed}")
    reliability = _or_todo(
        lambda: f"{mod.pass_hat_k(grid, 1):.3f} / {mod.pass_hat_k(grid, 5):.3f}", 1
    )
    print(f"pass^1 / pass^5 of PASS verdicts (your TODO 1): {reliability}")


if __name__ == "__main__":
    print(build_judge_prompt())
