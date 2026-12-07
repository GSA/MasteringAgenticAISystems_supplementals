"""
Optional live sweep: the same trade-off, measured on a real model.

Three fictional policy questions, each asked with the first k policy excerpts in
the prompt (retrieval depth), at each temperature. Provided code; `llm` is any
object with `generate(prompt, **kwargs) -> str`. Calls: temps x ks x 3 questions
(18 by default), no retries: the first backend error stops the sweep.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

POLICY = {
    "P1": "Weekly certifications are filed each week between Sunday and Friday.",
    "P2": "A late weekly certification is accepted for up to 17 days after the "
    "week ends.",
    "P3": "The first eligible week of a new claim is an unpaid waiting week.",
    "P4": "The maximum weekly benefit in benefit year 2026 is $612.",
    "P5": "Claimants must log 4 work-search contacts each week.",
    "P6": "Appeals must be filed within 23 calendar days of the determination's "
    "mailing date.",
    "P7": "Overpayment waivers may be requested within 30 days of the overpayment "
    "notice.",
    "P8": "Direct-deposit changes take 2 business days to take effect.",
}
QUESTIONS = {
    "L1": ("What is the maximum weekly benefit in 2026, in dollars?", 612),
    "L2": ("How many work-search contacts are required each week?", 4),
    "L3": ("How many calendar days does a claimant have to file an appeal?", 23),
}
# Retrieval order. At k=1, L3 sees only a distractor (the 30-day waiver rule).
RANKED = {
    "L1": ["P4", "P3", "P1", "P5"],
    "L2": ["P5", "P1", "P2", "P8"],
    "L3": ["P7", "P6", "P2", "P3"],
}


def build_prompt(qid: str, k: int) -> str:
    """The prompt for one question with its first k retrieved excerpts."""
    excerpts = "\n".join(f"- {POLICY[p]}" for p in RANKED[qid][:k])
    return (
        "Use only these policy excerpts to answer.\n\n"
        f"{excerpts}\n\n"
        f"Question: {QUESTIONS[qid][0]}\n"
        "Reply with the number only."
    )


def check_answer(reply: str, expected: int) -> bool:
    """True when the first integer in the reply is the expected one."""
    # Some local models print their reasoning first; grade only the answer.
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    found = re.search(r"\d+", text.replace("$", "").replace(",", ""))
    return found is not None and int(found.group()) == expected


def ignores_temperature(model: str) -> bool:
    """True for models whose vendor says temperature is accepted but ignored.

    Google's docs (read December 2026): Gemini 3.6 and later, Gemini 4, and
    Gemini 3.5 Flash-Lite. Sweeping temperature on them measures nothing.
    """
    found = re.search(r"gemini-(\d+)(?:\.(\d+))?", model.lower())
    if found is None:
        return False
    version = (int(found.group(1)), int(found.group(2) or 0))
    return version >= (3, 6) or (version == (3, 5) and "flash-lite" in model.lower())


def live_sweep(  # pylint: disable=too-many-locals
    llm: Any,
    temps: Sequence[Optional[float]] = (0.0, 0.7, 1.0),
    ks: Sequence[int] = (1, 4),
    clock: Callable[[], float] = time.perf_counter,
    price_per_1k: float = 0.0005,
) -> List[Dict[str, Any]]:
    """One row per (temperature, k). A temperature of None is left unset."""
    rows = []
    for temp in temps:
        for k in ks:
            label = "default" if temp is None else f"{temp:.1f}"
            cid = f"t{label}-k{k}"
            sampling = {} if temp is None else {"temperature": temp}
            answers: Dict[str, str] = {}
            seconds: List[float] = []
            right, characters = 0, 0
            for qid, (_, expected) in QUESTIONS.items():
                prompt = build_prompt(qid, k)
                start = clock()
                try:
                    reply = llm.generate(prompt, cache=False, **sampling)
                except Exception as exc:
                    # Same exception type; the message now says where it happened.
                    exc.args = (f"{cid} {qid}: {exc}", *exc.args[1:])
                    raise
                seconds.append(clock() - start)
                answers[qid] = reply
                right += check_answer(reply, expected)
                characters += len(prompt) + len(reply)
            n = len(QUESTIONS)
            rows.append(
                {
                    "config_id": cid,
                    "temperature": temp,
                    "retrieval_k": k,
                    "accuracy": right / n,
                    # Nearest rank; with 3 calls, the slowest. Price is illustrative.
                    "p95_s": sorted(seconds)[-(-95 * n // 100) - 1],
                    "cost_usd": characters / 4 / n / 1000 * price_per_1k,
                    "answers": answers,
                    "calls": n,
                }
            )
    return rows


def print_live_table(rows: Sequence[Dict[str, Any]]) -> None:
    """Print one line per configuration with PASS or FAIL for each question."""
    print("config         accuracy  P95 (s)  $/question   " + "    ".join(QUESTIONS))
    for row in rows:
        verdicts = "  ".join(
            "PASS" if check_answer(row["answers"][qid], expected) else "FAIL"
            for qid, (_, expected) in QUESTIONS.items()
        )
        print(
            f"{row['config_id']:<14} {row['accuracy']:.2f}      "
            f"{row['p95_s']:<8.2f} {row['cost_usd']:.6f}     {verdicts}"
        )
    print("Three questions per row: a hint, not a measurement.")
