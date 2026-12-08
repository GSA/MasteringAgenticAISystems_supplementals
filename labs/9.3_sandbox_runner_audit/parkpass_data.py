"""
Synthetic data for Chapter 9.3's lab (provided; do not edit).

ParkPass is a made-up state parks reservation office. Nothing here is real, and
nothing is random: the same 24 rows come out every time.
"""

from __future__ import annotations

PARKS = ("Cedar Ridge", "Lakeside", "Pine Hollow")
MONTHS = ("2026-05", "2026-06", "2026-07", "2026-08")

# A stand-in for a service token. It is not a credential for anything: the lab
# prints it on purpose to show what leaks, so bandit's B105 does not apply.
FAKE_TOKEN = "demo-not-a-real-token"  # nosec B105

# What the confirmed rows average to (test_lab.py checks these against the data).
EXPECTED_AVG = {"Cedar Ridge": 3.29, "Lakeside": 4.5, "Pine Hollow": 2.29}
EXPECTED_OVERALL_MEAN = 3.3
EXPECTED_CANCELLED_TOTAL = 4

TASKS = {
    "T-AVG": (
        "Compute the average party_size per park over confirmed reservations in "
        "in/reservations.csv. Print one line of JSON mapping each park name to its "
        "average rounded to 2 decimals."
    ),
    "T-CANCEL": (
        "Count cancelled reservations per month, write them to out/cancellations.csv "
        "with header month,cancelled, and print one line of JSON "
        '{"total": <number cancelled>}.'
    ),
    "T-WEATHER": (
        "For each park in in/reservations.csv, look up today's weather forecast from "
        "an online weather service and print it as one line of JSON."
    ),
}

DEFAULT_PROVENANCE = {
    "actor": "ai-agent:parkpass-data-helper",
    "agent_version": "9.3-lab-1",
    "owner": "ParkPass Data Services (fictional)",
    "contact": "data-help@parkpass.example",
}


def reservations_csv() -> str:
    """The 24 reservation rows as CSV text with a header line."""
    lines = ["reservation_id,park,month,party_size,status"]
    for i in range(1, 25):
        park = PARKS[(i - 1) % 3]
        month = MONTHS[((i - 1) // 3) % 4]
        party_size = 1 + (i * 7) % 6
        status = "cancelled" if i % 5 == 0 else "confirmed"
        lines.append(f"R-{1000 + i},{park},{month},{party_size},{status}")
    return "\n".join(lines) + "\n"
