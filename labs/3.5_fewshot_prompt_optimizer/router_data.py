"""
Chapter 3.5 Lab: synthetic data for the Harbor County message router.

The office, the residents, the messages and the logs are all made up. Nothing is
random: every run sees the same records.

Two house rules shape the gold labels and are NOT in the queue descriptions:
  R1  hearings, terminations, and deadlines within 7 days go to ESCALATE
  R2  login and verification-code problems go to ACCOUNT, even with an error code
"""

from __future__ import annotations

from typing import Optional

LABELS = ["BILLING", "TECH", "ACCOUNT", "ESCALATE"]

BASE_INSTRUCTION = (
    "You route resident messages for the Harbor County Benefits Contact Center. "
    "Choose exactly one queue:"
)
QUEUE_LINES = [
    "BILLING - payments, premiums, refunds, statements",
    "TECH - portal errors, pages not loading, failed uploads or printing",
    "ACCOUNT - profile, phone, email, and mailing address changes",
    "ESCALATE - requests to speak with a caseworker",
]
# States rule R2 only. Rule R1 never appears in any instruction.
RULE_SENTENCE = (
    "Login, password, and verification-code problems go to ACCOUNT, "
    "even when the portal shows an error code."
)
REPLY_RULE = "Reply with the queue name only."


def _item(item_id: str, label: str, rule: str, text: str) -> dict:
    return {"id": item_id, "text": text, "label": label, "rule": rule}


def _log(
    log_id: str,
    label: str,
    text: str,
    *,
    resolved: bool = True,
    reassigned_to: Optional[str] = None,
    thumbs: Optional[str] = None,
) -> dict:
    """One logged routing decision: `label` is the queue the router chose."""
    return {
        "id": log_id,
        "text": text,
        "label": label,
        "resolved": resolved,
        "reassigned_to": reassigned_to,
        "thumbs": thumbs,
    }


# Dev split: used to choose a configuration.
DEV = [
    _item(
        "D1",
        "BILLING",
        "easy",
        "I was charged twice for my October premium. Can you refund the extra "
        "payment?",
    ),
    _item(
        "D2",
        "TECH",
        "easy",
        "The document upload page spins forever and never finishes loading.",
    ),
    _item(
        "D3",
        "ACCOUNT",
        "R2",
        "The portal shows error 403 every time I type my password.",
    ),
    _item(
        "D4",
        "ACCOUNT",
        "R2",
        "My verification code is rejected with error code E-17, so I cannot sign in.",
    ),
    _item(
        "D5",
        "ESCALATE",
        "R1",
        "I have a hearing about my overpayment on Monday and still don't understand "
        "the statement.",
    ),
    _item(
        "D6",
        "ESCALATE",
        "R1",
        "My benefits stop in 3 days unless I upload the income form, but the upload "
        "button is greyed out.",
    ),
]

# Test split: touched once, after the choice is made.
TEST = [
    _item(
        "T1",
        "BILLING",
        "easy",
        "My autopay took the premium twice this month. Please fix the extra charge.",
    ),
    _item(
        "T2",
        "TECH",
        "easy",
        "The portal crashes when I click Print on my approval letter.",
    ),
    _item(
        "T3",
        "ACCOUNT",
        "R2",
        "After the update I get error 500 whenever I try to reset my password.",
    ),
    _item(
        "T4",
        "ACCOUNT",
        "R2",
        "The text message with my verification code never arrives, and the login "
        "page says error 401.",
    ),
    _item(
        "T5",
        "ESCALATE",
        "R1",
        "My termination notice says coverage ends Friday. Can I pay the balance "
        "online to keep it?",
    ),
    _item(
        "T6",
        "ESCALATE",
        "R1",
        "The appeal deadline is in 5 days and the form page keeps timing out.",
    ),
]

# 33 logged decisions, in log order.
LOGS = [
    _log("L01", "BILLING", "Why is my monthly statement higher than last month?"),
    _log("L02", "TECH", "The portal home page is blank in my browser."),
    _log("L03", "ACCOUNT", "I need to change the phone number on my profile."),
    _log(
        "L04",
        "ESCALATE",
        "I want to speak to a caseworker about my household situation.",
    ),
    _log(
        "L05",
        "BILLING",
        "I paid by check but the payment is not showing on my statement.",
        thumbs="down",
    ),
    _log("L06", "TECH", "My upload of pay stubs fails at 99 percent."),
    _log(
        "L07",
        "ACCOUNT",
        "I get error 403 after entering my password, so I cannot sign in.",
    ),
    _log(
        "L08",
        "ESCALATE",
        "My hearing is next Tuesday and I need help with my overpayment.",
    ),
    _log("L09", "BILLING", "How do I set up automatic payments for my premium?"),
    _log("L10", "TECH", "The Print button on my notice does nothing."),
    _log("L11", "ACCOUNT", "The password reset page shows error 500."),
    _log("L12", "ESCALATE", "My termination notice says my benefits end this Friday."),
    _log(
        "L13",
        "BILLING",
        "I got an overpayment letter and want to set up a repayment plan.",
    ),
    _log(
        "L14",
        "TECH",
        "The renewal page keeps timing out when I press Submit.",
        thumbs="down",
    ),
    _log(
        "L15",
        "ACCOUNT",
        "My verification code says invalid, error E-12, and I am locked out.",
    ),
    _log(
        "L16",
        "ESCALATE",
        "The appeal deadline is in 4 days and I cannot finish the form.",
    ),
    _log("L17", "BILLING", "Can I get a refund for a duplicate premium charge?"),
    _log("L18", "TECH", "Images on the document upload page do not load."),
    _log("L19", "ACCOUNT", "I never receive the verification code text when I log in."),
    _log(
        "L20",
        "ESCALATE",
        "My coverage stops in 2 days unless I upload a form, and the upload keeps "
        "failing.",
    ),
    # Reassigned: staff moved these to another queue, so the logged label is wrong.
    _log(
        "L21",
        "TECH",
        "Error 403 when I enter my password on the portal.",
        reassigned_to="ACCOUNT",
        thumbs="up",
    ),
    _log(
        "L22",
        "TECH",
        "Verification code rejected with an error code; I cannot sign in.",
        reassigned_to="ACCOUNT",
        thumbs="up",
    ),
    _log(
        "L23",
        "TECH",
        "Password reset gives error 500 after the update.",
        reassigned_to="ACCOUNT",
    ),
    _log(
        "L24",
        "BILLING",
        "I have a hearing on my overpayment and the statement is confusing.",
        reassigned_to="ESCALATE",
        thumbs="up",
    ),
    _log(
        "L25",
        "BILLING",
        "My termination notice says coverage ends Friday; can I pay online?",
        reassigned_to="ESCALATE",
    ),
    _log(
        "L26",
        "TECH",
        "The appeal deadline is soon and the form page times out.",
        reassigned_to="ESCALATE",
    ),
    # Unresolved: nobody confirmed that the route worked.
    _log(
        "L27", "TECH", "How do I download my tax form from the portal?", resolved=False
    ),
    _log(
        "L28",
        "BILLING",
        "Can you explain the charge on my statement?",
        resolved=False,
        thumbs="down",
    ),
    _log("L29", "ACCOUNT", "I need to update my email address.", resolved=False),
    # Repeats of earlier records.
    _log("L30", "BILLING", "why is my monthly statement  higher than last month?"),
    _log("L31", "TECH", "The Print button on my notice does nothing!"),
    # Copies of held-out items (D3 and T5).
    _log("L32", "ACCOUNT", "The portal shows error 403 every time I type my password."),
    _log(
        "L33",
        "ESCALATE",
        "My termination notice says coverage ends Friday. Can I pay the balance "
        "online to keep it?",
    ),
]
