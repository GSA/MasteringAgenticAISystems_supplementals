"""
Chapter 5.3 Lab: optional live sampling. Provided code, not a TODO.

Two modes, and they are different techniques:
- "temperature": one fixed prompt sampled again and again at temperature 1.0.
  This is self-consistency.
- "prompt-ensemble": five different instructions at the model's default sampling,
  for backends that cannot set temperature (plain google.colab.ai). It is NOT
  temperature sampling.

No reply is ever cached or executed. `python3 live_sc.py` prints the prompts
without calling any model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

FINAL_LINE = (
    "End with one final line in the form 'Answer: <value>'. "
    "For dollar amounts give the number only."
)
PROMPT_VARIANTS = (
    "Solve the problem step by step.",
    "First list every quantity given, then compute.",
    "Estimate the result roughly, then compute it exactly and compare.",
    "Work as a careful benefits auditor who double-checks each arithmetic step.",
    "Solve it, then verify by working backwards from your answer.",
)
LIVE_TEMPERATURE = 1.0
BANNERS = {
    "temperature": "MODE: temperature sampling (t=1.0), one fixed prompt: "
    "self-consistency",
    "prompt-ensemble": "MODE: prompt ensembling (5 instruction variants, default "
    "sampling): NOT temperature sampling",
}


@dataclass(frozen=True)
class LiveQuestion:
    """A fictional question with its known answer."""

    qid: str
    kind: str
    gold: str
    text: str


_L1 = (
    "A household's gross monthly income is $2,340. The program subtracts a $50 "
    "standard deduction, then subtracts 20% of the remaining income. What is the "
    "countable income in dollars?"
)
_L2 = (
    "A $612 monthly benefit is prorated for the first month. The application was "
    "filed on day 19 of a 30-day month, and benefits count from the filing day, "
    "inclusive. What is the prorated benefit in whole dollars, rounded down?"
)
_L3 = (
    "An applicant works 26 hours per week at $14.50 per hour. Monthly earned "
    "income uses 4.3 weeks per month and is rounded down to whole dollars. "
    "What is it?"
)
_L4 = (
    "Two program caps are fractions of the same base amount: cap A is 3/7 of it "
    "and cap B is 5/12 of it. Which cap is larger? Answer with the letter."
)
LIVE_QUESTIONS = (
    LiveQuestion("L1", "number", "1832", _L1),
    LiveQuestion("L2", "number", "244", _L2),
    LiveQuestion("L3", "number", "1621", _L3),
    LiveQuestion("L4", "choice", "A", _L4),
)


class LiveBudgetError(RuntimeError):
    """The next call would pass max_calls."""


class LiveCallError(RuntimeError):
    """A model call failed or returned nothing."""


class TemperatureRejected(RuntimeError):
    """The model refused the temperature setting."""

    def __init__(self, calls_used: int):
        super().__init__(f"temperature rejected after {calls_used} call(s)")
        self.calls_used = calls_used


@dataclass
class LiveGrid:
    """Replies per question ID, in sample order."""

    texts: dict[str, list[str]]
    calls: int
    mode: str
    model: str


def build_prompt(q: LiveQuestion, mode: str, i: int) -> str:
    """Sample i's prompt: always the same one in temperature mode."""
    variant = 0 if mode == "temperature" else i % len(PROMPT_VARIANTS)
    return f"{PROMPT_VARIANTS[variant]} {FINAL_LINE}\n\nProblem: {q.text}"


def pick_mode(llm: Any) -> str:
    """Temperature sampling where the backend can set it, else prompt ensembling."""
    return (
        "temperature" if llm.info["supports"].get("temperature") else "prompt-ensemble"
    )


def collect(
    llm: Any,
    questions: Sequence[LiveQuestion],
    n: int = 5,
    mode: str | None = None,
    max_calls: int = 20,
) -> LiveGrid:
    """Sample each question n times, never more than max_calls calls in all."""
    mode = mode or pick_mode(llm)
    if mode not in BANNERS:
        raise ValueError(f"unknown mode: {mode!r}")
    if mode == "temperature" and pick_mode(llm) != "temperature":
        raise ValueError("this backend cannot set temperature; use prompt-ensemble")
    settings: dict[str, Any] = {"cache": False}  # a cached reply cannot vary
    if mode == "temperature":
        settings["temperature"] = LIVE_TEMPERATURE
    texts: dict[str, list[str]] = {}
    calls = 0
    for q in questions:
        texts[q.qid] = []
        for i in range(n):
            if calls >= max_calls:
                raise LiveBudgetError(f"stopped at {max_calls} calls ({q.qid})")
            calls += 1
            try:
                reply = llm.generate(build_prompt(q, mode, i), **settings)
            except Exception as exc:  # always re-raised, with the question ID
                rejected = getattr(exc, "param", None) == "temperature"
                if rejected and mode == "temperature":
                    raise TemperatureRejected(calls) from exc
                raise LiveCallError(f"{q.qid}: {type(exc).__name__}: {exc}") from exc
            if not reply.strip():
                raise LiveCallError(f"{q.qid}: the model returned an empty reply")
            texts[q.qid].append(reply)
    model = f"{llm.info['backend']}/{llm.info['model'] or 'default model'}"
    return LiveGrid(texts, calls, mode, model)


def collect_with_fallback(
    llm: Any,
    questions: Sequence[LiveQuestion],
    fallback_questions: Sequence[LiveQuestion] | None = None,
    n: int = 5,
    max_calls: int = 20,
) -> LiveGrid:
    """collect(); if temperature is refused, switch to prompt ensembling."""
    try:
        return collect(llm, questions, n=n, max_calls=max_calls)
    except TemperatureRejected as refusal:
        print(f"{refusal}. Switching to prompt ensembling.")
        grid = collect(
            llm,
            fallback_questions or questions,
            n=n,
            mode="prompt-ensemble",
            max_calls=max_calls - refusal.calls_used,
        )
        grid.calls += refusal.calls_used
        return grid


def summarize_grid(mod: Any, grid: LiveGrid) -> list[dict[str, Any]]:
    """Extract and vote on each question's replies with the functions in `mod`."""
    known = {q.qid: q for q in LIVE_QUESTIONS}
    rows = []
    for qid, texts in grid.texts.items():
        q = known[qid]
        openings = [" ".join(t.split())[:40] for t in texts]
        row: dict[str, Any] = {"qid": qid, "gold": q.gold, "openings": openings}
        row["distinct_replies"] = len(set(texts))
        row["raw"] = [mod.raw_answer(t) for t in texts]  # works before TODO 1
        try:
            answers = [mod.extract_answer(t, q.kind) for t in texts]
            row["answers"] = answers
            row["distinct_answers"] = len(set(answers) - {None})
            row["single_ok"] = answers[0] == q.gold
            result = mod.vote(answers)
            row["majority"] = result
            row["majority_ok"] = result.answer == q.gold
            row["adaptive"] = mod.adaptive_vote(
                mod.from_list(answers),
                k_min=min(3, len(answers)),
                k_max=len(answers),
                unanimous_stop=False,
            )
        except NotImplementedError as todo:
            row["todo"] = str(todo)
        rows.append(row)
    return rows


def print_live_report(rows: list[dict[str, Any]], grid: LiveGrid) -> None:
    """The mode first, then each question's replies, answers and vote."""
    print(BANNERS[grid.mode])
    print(f"Model: {grid.model}; {grid.calls} calls")
    for row in rows:
        print(f"\n{row['qid']} (correct answer: {row['gold']})")
        if "answers" in row:
            shown = [str(answer) for answer in row["answers"]]
        else:
            shown = [f"raw answer line {raw!r}" for raw in row["raw"]]
        for i, (opening, answer) in enumerate(zip(row["openings"], shown)):
            print(f"  sample {i}: {opening!r} -> {answer}")
        count = len(row["openings"])
        if "answers" not in row:
            print(f"  distinct raw answers: {len(set(row['raw']) - {None})}")
        print(f"  distinct replies: {row['distinct_replies']} of {count}")
        if row["distinct_replies"] == 1 and count > 1:
            print("  NOTE: identical replies, so voting cannot correct anything here.")
        if "distinct_answers" in row:
            print(f"  distinct answers: {row['distinct_answers']}")
            print(f"  first sample alone: {'PASS' if row['single_ok'] else 'FAIL'}")
        if "majority" in row:
            result = row["majority"]
            verdict = "PASS" if row["majority_ok"] else "FAIL"
            tied = ", tied" if result.tie else ""
            print(f"  majority: {result.answer} share {result.share:.2f}{tied}", end="")
            print(f": {verdict}")
        if "adaptive" in row:
            stop = row["adaptive"]
            print(f"  lossless adaptive: {stop.answer} after {stop.used} of {count}")
        if "todo" in row:
            print(f"  {row['todo']} not done")


if __name__ == "__main__":
    for question in LIVE_QUESTIONS:
        print(f"{question.qid}: {build_prompt(question, 'temperature', 0)}\n")
