"""
Chapter 5.1 Lab: synthetic data (read-only).

The Harbor Point County Permit and Records Desk is fictional, and so are its fees,
codes, queues, and people. Five questions need several steps and hide a trap; three
are single-step lookups. Every gold answer can be checked by hand.
"""

from __future__ import annotations

from typing import Any

MODES = ("direct", "zero_shot_cot", "few_shot_cot")

# The lines that make the three prompt modes different.
DIRECT_INSTRUCTION = (
    "Do not explain. Reply with exactly one line in the form 'Answer: <value>'."
)
ZERO_SHOT_TRIGGER = "Let's think step by step."
ANSWER_LINE_RULE = "End with one final line in the form 'Answer: <value>'."
FEW_SHOT_HEADER = (
    "Solve the last question the same way as the worked examples. " + ANSWER_LINE_RULE
)

# A number such as 270, -3, 1,880 or 384.44.
NUMBER_PATTERN = r"-?\d[\d,]*(?:\.\d+)?"

# The two worked demonstrations for few-shot CoT: Given, Steps, Check, Answer.
DEMOS: list[dict[str, Any]] = [
    {
        "question": (
            "A banner permit costs $80 plus $10 for each day beyond 3 days. Seniors "
            "get 25% off the total. A senior requests a banner for 7 days. What is "
            "the fee in dollars? Give digits only."
        ),
        "given": "base $80; $10 per day beyond 3; 7 days; senior 25% off.",
        "steps": [
            "Extra days = 7 - 3 = 4.",
            "Surcharge = 4 x 10 = 40.",
            "Subtotal = 80 + 40 = 120.",
            "Senior: 120 x 0.75 = 90.",
        ],
        "check": "90 / 0.75 = 120 = 80 + 40. OK",
        "answer": "90",
    },
    {
        "question": (
            "A form received on Friday, June 12 is due 4 business days later. The "
            "receipt day, Saturdays, and Sundays do not count. On what day of June "
            "is it due? Give the day number only."
        ),
        "given": "received Fri Jun 12; 4 business days; weekends do not count.",
        "steps": [
            "Sat 13 and Sun 14 do not count.",
            "Mon 15 = 1, Tue 16 = 2, Wed 17 = 3, Thu 18 = 4.",
        ],
        "check": "4 counted days, none on a weekend. OK",
        "answer": "18",
    },
]


def _item(
    item_id: str,
    family: str,
    gold: Any,
    question: str,
    labels: tuple[str, ...] = (),
) -> dict[str, Any]:
    kind = "label" if labels else "number"
    return {
        "id": item_id,
        "family": family,
        "kind": kind,
        "question": question,
        "gold": gold,
        "labels": labels,
    }


ITEMS: list[dict[str, Any]] = [
    _item(
        "M1",
        "multi",
        270,
        "A sign permit costs a $120 base fee plus $15 for each square foot over 20 "
        "square feet. Applications filed online get 10% off the total fee. A "
        "32-square-foot sign is filed online. What is the fee in dollars? Give "
        "digits only.",
    ),
    _item(
        "M2",
        "multi",
        17,
        "A records request is received on Thursday, March 5. The reply is due 7 "
        "business days later. The day of receipt does not count, Saturdays and "
        "Sundays do not count, and Monday, March 9 is a holiday that does not "
        "count. On what day of March is the reply due? Give the day number only.",
    ),
    _item(
        "M3",
        "multi",
        156,
        "Inspection van A leaves the north depot at 08:00 driving south at 60 km/h. "
        "Van B leaves the south depot at 09:00 driving north at 90 km/h on the same "
        "300 km road. How many minutes after 08:00 do they meet? Give digits only.",
    ),
    _item(
        "M4",
        "multi",
        280,
        "A records room holds 480 boxes. In January, 25% of them are shredded. In "
        "February, 60 new boxes arrive, and then one third of all boxes on hand are "
        "moved to the annex. How many boxes remain in the records room? Give digits "
        "only.",
    ),
    _item(
        "M5",
        "multi",
        1880,
        "An inspector earns $32 per hour. Hours over 40 in a week are paid at 1.5 "
        "times the hourly rate, but overtime pay is capped at $600 per week. The "
        "inspector worked 56 hours this week. What is the total pay in dollars for "
        "the week? Give digits only.",
    ),
    _item(
        "L1",
        "lookup",
        "SGN",
        "Office codes: building permits = BLD; food service = FSV; signs = SGN; "
        "fire inspections = FIR. Which office code handles a sign permit? Answer "
        "with one of: BLD, FSV, SGN, FIR.",
        ("BLD", "FSV", "SGN", "FIR"),
    ),
    _item(
        "L2",
        "lookup",
        95,
        "Fee schedule: fence permit $45; deck permit $95; shed permit $60. What is "
        "the fee in dollars for a deck permit? Give digits only.",
    ),
    _item(
        "L3",
        "lookup",
        "RECORDS",
        "Route this request to one queue: BILLING, PERMITS, or RECORDS. Request: "
        "'Please send me a copy of my 2019 inspection report.' Answer with one "
        "queue name.",
        ("BILLING", "PERMITS", "RECORDS"),
    ),
]

ITEMS_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in ITEMS}

# We Do: the chapter's opening train problem, with both times on one clock.
TRAIN_ITEM = _item(
    "TRAIN",
    "multi",
    384,
    "Train A leaves Chicago at 8:00 am traveling toward New York at 60 mph. Train B "
    "leaves New York at 9:00 am traveling toward Chicago at 75 mph. Both departure "
    "times are on the same clock (ignore time zones). Assume the track between the "
    "cities is 790 miles. How many minutes after 8:00 am do the trains meet? Round "
    "to the nearest minute and give digits only.",
)

# Hand-written, not model output: it reads smoothly and is wrong.
PLAUSIBLE_TRACE = (
    "First, the distance is 790 miles. The closing speed is 60 + 75 = 135 mph. "
    "790 / 135 = 5.85 hours, which is 351 minutes after 8:00 am.\n"
    "Answer: 351"
)

# The smaller set that the live self-check uses.
LIVE_MULTI = ("M1", "M2", "M3", "M5")
LIVE_LOOKUP = ("L1", "L3")
