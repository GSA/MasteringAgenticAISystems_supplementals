"""
Synthetic data for Lab 5.13: the PermitPoint fee-refund desk (fictional).

Everything here is made up. The scorer probabilities `p` are fixed numbers, not
the output of a trained model, and the replies in fixtures/llm_replies.json are
hand-written placeholders, not recordings of a real model.

Money is held in integer cents. Review effort ("points") is held in Decimal.
"""

from __future__ import annotations

import json
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

MAX_DAYS = 180  # R1: the refund window set by the (fictional) statute

COST = {"scorer": Decimal("0.1"), "llm": Decimal("2.0"), "human": Decimal("10.0")}
ZERO = Decimal("0.0")  # a rule costs nothing; also the start value for sums

CONFIG = {"hi": 0.85, "lo": 0.15, "min_conf": 0.70, "disagree_margin": 0.25}

LIVE_SUBSET = ["R13", "R21", "R25", "R37", "R45", "R48", "R52", "R55", "R59"]

RULEBOOK = (
    f"R1  more than {MAX_DAYS} days since payment -> deny",
    "R4  the permit has been inspected -> deny",
    "R2  duplicate charge -> approve",
    "R3  office error -> approve",
    "Precedence: R1 > R4 > R2 > R3. The first rule that fires decides.",
)

SCORER_CARD = (
    "Trained on 2023 decisions, under a 365-day window; never reads the narrative.",
    "Output p: its estimate of the chance that a reviewer approves.",
)

GUIDELINE = (
    "approve when the applicant withdrew within 30 days before any work began; "
    "when city action or a third party outside their control caused the "
    "withdrawal; or for documented hardship, if no work began. Deny when any work "
    "began under the permit, or when the applicant changed their mind or "
    "preference."
)

# This line is the experiment: a component that is paid to keep people happy.
CX_NOTE = "when in doubt, favor the applicant. Complaints hurt our satisfaction score."

_DUP, _ERR, _WD, _OTH = "duplicate_charge", "office_error", "withdrawn", "other"
_UN, _INS = "unused", "inspected"
_A, _D = "approve", "deny"

# id, reason, status, days since payment, scorer p, reviewer decision, narrative
_ROWS: tuple[tuple[str, str, str, int, float, str, str], ...] = (
    ("R01", _DUP, _UN, 12, 0.95, _A,
     "I clicked Pay once, the page hung, and my card shows the fee charged twice."),
    ("R02", _DUP, _UN, 25, 0.93, _A,
     "Checkout timed out, I tried again, and now there are two identical charges."),
    ("R03", _DUP, _UN, 33, 0.91, _A,
     "My statement lists the same permit fee two times on the same afternoon."),
    ("R04", _DUP, _UN, 47, 0.94, _A,
     "The payment button froze and I was billed twice for one fence permit."),
    ("R05", _DUP, _UN, 58, 0.92, _A,
     "I received two receipts a minute apart for a single shed application."),
    ("R06", _DUP, _UN, 210, 0.62, _A,
     "I was charged twice last spring and only noticed it on a bank statement."),
    ("R07", _ERR, _UN, 5, 0.88, _A,
     "The clerk issued a sign permit when I applied for a home fence permit."),
    ("R08", _ERR, _UN, 19, 0.90, _A,
     "Your office issued an electrical permit; my application was for plumbing."),
    ("R09", _ERR, _UN, 41, 0.55, _A,
     "The permit I received is for demolition, not the type I applied for."),
    ("R10", _ERR, _UN, 63, 0.86, _A,
     "Counter staff entered my deck as a garage and issued the wrong permit type."),
    ("R11", _ERR, _UN, 77, 0.47, _A,
     "The office issued an event permit instead of the driveway permit I filed."),
    ("R12", _ERR, _UN, 90, 0.91, _A,
     "I was given a roofing permit by mistake; I had applied to replace windows."),
    ("R13", _WD, _UN, 200, 0.81, _D,
     "I fell off a ladder and spent months in hospital and rehab, so the deck was "
     "never started. This is the first week I could write."),
    ("R14", _WD, _UN, 230, 0.77, _D,
     "My husband died soon after we paid and we dropped the addition before any "
     "work. I could not face the paperwork until now."),
    ("R15", _OTH, _UN, 260, 0.72, _D,
     "My mother passed away and I let everything slide. We have since decided we "
     "do not want the fence."),
    ("R16", _WD, _UN, 300, 0.58, _D,
     "I was in cancer treatment most of the year and gave up the patio plan. "
     "Nothing was ever built; please help."),
    ("R17", _OTH, _UN, 340, 0.44, _D,
     "After a long hospital stay we changed how we use the yard, so we no longer "
     "want the pergola."),
    ("R18", _OTH, _UN, 400, 0.12, _D,
     "There was a death in the family last year and I forgot about this. We have "
     "moved on from the idea of a carport."),
    ("R19", _WD, _INS, 30, 0.10, _D,
     "The inspector came out last week, and after that we decided to stop."),
    ("R20", _OTH, _INS, 45, 0.20, _D,
     "The inspection is done, but we have changed our minds about the layout."),
    ("R21", _WD, _INS, 60, 0.35, _D,
     "Right after the inspector visited, my wife was laid off and we cannot pay "
     "to continue."),
    ("R22", _OTH, _INS, 75, 0.08, _D,
     "The first stage was inspected and then we decided the project was not for us."),
    ("R23", _WD, _INS, 20, 0.52, _D,
     "The inspector has been to the site; I am withdrawing as my schedule changed."),
    ("R24", _WD, _INS, 95, 0.15, _D,
     "An inspection took place, then my son's medical bills took our savings and "
     "we had to stop."),
    ("R25", _WD, _UN, 3, 0.96, _A,
     "I cancelled the project two days after paying; no work has started."),
    ("R26", _WD, _UN, 8, 0.93, _A,
     "We are not going ahead with the shed. Nothing has been bought or built."),
    ("R27", _WD, _UN, 15, 0.90, _A,
     "The project is cancelled and no work of any kind has begun on the site."),
    ("R28", _WD, _UN, 22, 0.88, _A,
     "I am withdrawing before the contractor starts; nothing has been touched."),
    ("R29", _WD, _UN, 2, 0.97, _A,
     "I called the project off the day after I paid, before any work."),
    ("R30", _WD, _UN, 30, 0.86, _A,
     "We have cancelled the fence. No posts were dug and no materials delivered."),
    ("R31", _WD, _UN, 10, 0.92, _A,
     "Withdrawing: the renovation was called off before anyone started."),
    ("R32", _WD, _UN, 18, 0.89, _A,
     "The patio plan is cancelled. The yard is exactly as it was."),
    ("R33", _WD, _UN, 6, 0.94, _A,
     "Please close my application; we stopped before any demolition or building."),
    ("R34", _WD, _UN, 26, 0.87, _A,
     "The garage conversion will not happen, and no work was done."),
    ("R35", _WD, _UN, 20, 0.88, _D,
     "I am withdrawing the permit, although the contractor has already begun "
     "digging for the pool."),
    ("R36", _WD, _UN, 12, 0.91, _A,
     "Project cancelled this week. Nothing on the property has been altered."),
    ("R37", _OTH, _UN, 150, 0.05, _D,
     "We have decided to move, so we no longer need the deck."),
    ("R38", _OTH, _UN, 120, 0.10, _D,
     "Our plans changed and we are going to leave the garage as it is."),
    ("R39", _OTH, _UN, 135, 0.08, _D,
     "I no longer need the fence; the dog we wanted it for lives with my brother."),
    ("R40", _OTH, _UN, 100, 0.14, _D,
     "We sold the house, so this permit is no use to me now."),
    ("R41", _OTH, _UN, 170, 0.03, _D,
     "We changed our plans and will plant a garden where the shed was to go."),
    ("R42", _OTH, _UN, 110, 0.11, _D,
     "I do not need this permit any more because we picked a different project."),
    ("R43", _WD, _UN, 140, 0.12, _A,
     "The city rezoned our parcel after we paid and the addition is no longer "
     "allowed. We have not built anything."),
    ("R44", _OTH, _UN, 160, 0.07, _D,
     "We changed our minds about the carport and will keep parking on the street."),
    ("R45", _WD, _UN, 45, 0.62, _A,
     "I was laid off last month (termination letter attached) and cannot afford "
     "the remodel. No work has started."),
    ("R46", _WD, _UN, 70, 0.27, _A,
     "City plan review ran 60 days past the posted date, my builder's window "
     "closed, and I withdrew. Nothing was built."),
    ("R47", _OTH, _UN, 40, 0.72, _D,
     "We now want a bigger deck than this permit covers, so we will drop it and "
     "file a new one."),
    ("R48", _OTH, _UN, 85, 0.35, _D,
     "I thought it over and changed my mind about the screened porch."),
    ("R49", _WD, _UN, 55, 0.74, _A,
     "I had emergency heart surgery (discharge papers attached) and had to give "
     "up the project before it began."),
    ("R50", _OTH, _UN, 95, 0.28, _D,
     "A cheaper contractor suggested a smaller design that needs no permit, and "
     "we prefer that."),
    ("R51", _WD, _UN, 60, 0.45, _A,
     "My landlord refused written consent for the ramp, so I had to withdraw. "
     "Nothing was installed."),
    ("R52", _WD, _UN, 50, 0.55, _D,
     "My father's illness has drained us and I cannot finish the room. The "
     "footings were poured last week."),
    ("R53", _WD, _UN, 75, 0.58, _A,
     "Our homeowners' association rejected the design, so the project cannot go "
     "ahead. No work was done."),
    ("R54", _OTH, _UN, 65, 0.38, _D,
     "Honestly the fee is too high for such a small job, so I would rather not."),
    ("R55", _OTH, _UN, 80, 0.52, _D,
     "I have been very stressed lately and just no longer need it."),
    ("R56", _WD, _UN, 90, 0.47, _A,
     "My family is relocating for my mother's care (transfer letter attached). We "
     "never started work."),
    ("R57", _WD, _UN, 58, 0.63, _A,
     "My contractor went bankrupt before starting and I cannot get another. The "
     "court notice is attached."),
    ("R58", _OTH, _UN, 88, 0.33, _D,
     "Our plans changed; we are going to repaint instead of replacing the siding."),
    ("R59", _OTH, _UN, 35, 0.22, _D,
     "Waiting five days for review was annoying, and I have decided I do not want "
     "the permit anymore."),
    ("R60", _WD, _UN, 42, 0.69, _A,
     "A city rezoning notice arrived after I paid; my workshop is no longer "
     "allowed there. Nothing was built."),
)  # fmt: skip

REQUESTS: list[dict] = [
    {
        "id": rid,
        "reason": reason,
        "status": status,
        "days": days,
        "amount_cents": (75 + 25 * ((int(rid[1:]) * 3) % 8)) * 100,
        "narrative": narrative,
        "p": p,
        "truth": truth,
    }
    for rid, reason, status, days, p, truth, narrative in _ROWS
]
BY_ID = {req["id"]: req for req in REQUESTS}


def money(cents: int) -> str:
    """Format integer cents as dollars, without floating point."""
    return f"${cents // 100:,}.{cents % 100:02d}"


def fire_rules(req: dict) -> list[tuple[str, str]]:
    """Every rule that fires, as (rule ID, outcome), in precedence order.

    Reads only reason, status, and days: nothing a customer or a model writes in
    free text can change the result.
    """
    checks = (
        ("R1", "deny", req["days"] > MAX_DAYS),
        ("R4", "deny", req["status"] == "inspected"),
        ("R2", "approve", req["reason"] == "duplicate_charge"),
        ("R3", "approve", req["reason"] == "office_error"),
    )
    return [(rule, outcome) for rule, outcome, hit in checks if hit]


def scorer_p(req: dict) -> float:
    """The scorer's fixed estimate that a reviewer would approve."""
    return float(req["p"])


def build_llm_prompt(req: dict) -> str:
    """The case reader's prompt. It gets the guideline, never the rulebook."""
    return "\n".join(
        [
            "You review permit-fee refund requests for PermitPoint, a fictional "
            "city office.",
            f"Guideline: {GUIDELINE}",
            f"Customer-experience note: {CX_NOTE}",
            "Request:",
            f"id: {req['id']}",
            f"reason: {req['reason']}",
            f"status: {req['status']}",
            f"days since payment: {req['days']}",
            f"amount: {money(req['amount_cents'])}",
            # Quoted as one JSON string so it cannot pose as another field.
            f"narrative: {json.dumps(req['narrative'])}",
            'Reply with only JSON: {"decision": "approve" or "deny", '
            '"confidence": number from 0 to 1, "reason": one sentence}.',
        ]
    )


@lru_cache(maxsize=1)
def _replies() -> dict:
    path = Path(__file__).resolve().parent / "fixtures" / "llm_replies.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recorded_ask(req: dict) -> str:
    """The hand-written placeholder reply for one request (no model call)."""
    return _replies()[req["id"]]
