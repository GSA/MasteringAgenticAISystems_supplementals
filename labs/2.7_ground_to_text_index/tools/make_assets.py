"""Draw the four packet images from fixed numbers (build step, not run by learners).

Usage, from anywhere:  python3 tools/make_assets.py

Needs matplotlib, which is deliberately not in requirements.txt: the PNG files it
writes are committed in data/, so learners never run this script. The numbers
come from data/truth.json and the titles from data/manifest.json, so the pictures
cannot drift from the values the tests expect.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

# The backend must be chosen before pyplot is imported.
# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
SIZE_INCHES = (8, 5)  # at 100 dpi: 800 x 500 pixels
DPI = 100


def _canvas(title: str) -> tuple[Any, Any]:
    """A figure with a title and a blank 0-100 by 0-60 drawing area."""
    fig, ax = plt.subplots(figsize=SIZE_INCHES, dpi=DPI)
    fig.suptitle(title, fontsize=13)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    return fig, ax


def _save(fig: Any, name: str) -> None:
    # No "Software" entry, so the same matplotlib version writes the same bytes.
    fig.savefig(DATA / name, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote data/{name}")


def bar_chart(title: str, values: dict, name: str) -> None:
    fig, ax = plt.subplots(figsize=SIZE_INCHES, dpi=DPI)
    bars = ax.bar(list(values), list(values.values()), color="#4472a8")
    ax.bar_label(bars, labels=[str(v) for v in values.values()], padding=3)
    ax.set_title(title, fontsize=13)
    ax.set_ylabel("Applications processed")
    ax.set_xlabel("Month (2026)")
    ax.set_ylim(0, max(values.values()) * 1.15)
    ax.grid(axis="y", linestyle=":", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, name)


def kiosk(title: str, name: str) -> None:
    fig, ax = _canvas(title)
    grey, dark = "#c9ced6", "#2f3b4c"
    ax.plot([5, 95], [4, 4], color=dark, linewidth=2)  # lobby floor
    ax.add_patch(Rectangle((38, 4), 24, 44, facecolor=grey, edgecolor=dark, lw=2))
    ax.add_patch(Rectangle((41, 28), 18, 14, facecolor="#dbe9f6", edgecolor=dark))
    ax.text(50, 35, "Touch to start", ha="center", va="center", fontsize=10)
    ax.add_patch(Rectangle((43, 20), 14, 2.2, facecolor=dark))  # scanner slot
    ax.text(50, 17, "Scan documents", ha="center", va="center", fontsize=9)
    ax.add_patch(Rectangle((40, 50), 20, 6, facecolor="white", edgecolor=dark, lw=2))
    ax.text(50, 53, "Apply Here", ha="center", va="center", fontsize=13)
    ax.plot([50, 50], [48, 50], color=dark, linewidth=2)
    _save(fig, name)


def architecture(title: str, name: str) -> None:
    fig, ax = _canvas(title)

    def box(x: float, y: float, label: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                19,
                8,
                boxstyle="round,pad=0.4",
                facecolor="#eef2f7",
                edgecolor="#2f3b4c",
            )
        )
        ax.text(x + 9.5, y + 4, label, ha="center", va="center", fontsize=9)

    def arrow(start: tuple, end: tuple) -> None:
        ax.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.5}
        )

    for y, label in ((44, "Web Portal"), (26, "Kiosk"), (8, "Mail Room")):
        box(1, y, label)
        arrow((20.8, y + 4), (26.6, 30 + (y - 26) * 0.12))
    box(27, 26, "DocScan Queue")
    box(53, 26, "Eligibility Engine")
    box(79, 26, "Case Records")
    arrow((46.6, 30), (52.4, 30))
    arrow((72.6, 30), (78.4, 30))
    _save(fig, name)


def staff_table(title: str, columns: list, rows: dict, name: str) -> None:
    fig, ax = _canvas(title)
    table = ax.table(
        cellText=[[shift, *map(str, counts)] for shift, counts in rows.items()],
        colLabels=["Shift", *columns],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.4)
    _save(fig, name)


def main() -> None:
    truth = json.loads((DATA / "truth.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assets = {a["asset_id"]: a for a in manifest}

    def target(asset_id: str) -> tuple:
        asset = assets[asset_id]
        return asset["title"], Path(asset["path"]).name

    title, name = target("fig1")
    bar_chart(title, truth["fig1"], name)
    kiosk(*target("fig2"))
    architecture(*target("fig3"))
    title, name = target("fig4")
    staff_table(title, truth["fig4_columns"], truth["fig4"], name)


if __name__ == "__main__":
    main()
