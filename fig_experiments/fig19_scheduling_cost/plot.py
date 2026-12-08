#!/usr/bin/env python3
"""Fig. 19: plot 4x4 scheduling cost and performance relative to the bound."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402

DEFAULT_INPUT = ae.RESULTS / "fig19_scheduling_cost/scheduling_overhead_4x4.tsv"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig19_scheduling_cost.pdf"

FIGURE_SIZE = (7.15, 2.00)
FONT_FAMILY = style.font()
FONT_SIZE = 11
TITLE_SIZE = 12
LABEL_SIZE = 11.5
TICK_SIZE = 10.5
LEGEND_SIZE = 10.5

COLLECTIVES = (
    ("allgather", "AllGather"),
    ("alltoall", "AllToAll"),
    ("alltoallv", "AllToAllV"),
)
METHOD_ORDER = {   # method order of each panel
    "allgather": ("wave", "wheel", "bald", "bald_bt", "teccl"),
    "alltoall": ("twodline", "water", "bald", "bald_bt", "teccl"),
    "alltoallv": ("water", "bald", "bald_bt", "teccl"),
}
DISPLAY_NAMES = {
    "wave": "Wave",
    "wheel": "Wheel",
    "twodline": "2DLine",
    "water": "Water",
    "bald": "BALD",
    "bald_bt": "BALD-BT",
    "teccl": "TECCL",
}
COLORS = {
    "wave": "#4E79A7",
    "wheel": "#59A14F",
    "twodline": "#76B7B2",
    "water": "#E15759",
    "bald": "#B07AA1",
    "bald_bt": "#AA4499",
    "teccl": "#F28E2B",
}


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont, fontManager

    try:
        font_path = findfont(
            FontProperties(family=FONT_FAMILY), fallback_to_default=False
        )
    except ValueError as error:
        raise SystemExit(f"{FONT_FAMILY!r} is required") from error
    fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.sans-serif": [FONT_FAMILY],
            "font.size": FONT_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def _load(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return {(row["collective"], row["method"]): row for row in rows}


def plot(input_path: Path, output: Path) -> None:
    rows = _load(input_path)
    plt = _configure_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE)

    for panel_index, ((collective, title), axis) in enumerate(
        zip(COLLECTIVES, axes)
    ):
        methods = METHOD_ORDER[collective]
        x = list(range(len(methods)))
        times = []
        efficiencies = []
        statuses = []
        for method in methods:
            row = rows.get((collective, method), {})
            times.append(
                float(row["scheduling_time_us"])
                if row.get("scheduling_time_us")
                else math.nan
            )
            efficiencies.append(
                float(row["bound_efficiency"]) * 100
                if row.get("bound_efficiency")
                else math.nan
            )
            statuses.append(row.get("status", "missing"))

        finite_times = [value for value in times if math.isfinite(value) and value > 0]
        floor = 10 ** math.floor(math.log10(min(finite_times))) if finite_times else 1
        bar_values = [value if math.isfinite(value) else floor for value in times]
        bars = axis.bar(
            x,
            bar_values,
            width=0.62,
            color=[COLORS[method] for method in methods],
            edgecolor="#333333",
            linewidth=0.55,
            zorder=2,
        )
        axis.set_yscale("log")
        axis.set_title(title, pad=4)
        axis.set_xticks(x)
        axis.set_xticklabels(
            [DISPLAY_NAMES[method] for method in methods],
            rotation=25,
            ha="right",
        )
        axis.grid(axis="y", which="both", linestyle=":", linewidth=0.55, alpha=0.65)
        axis.spines[["top", "right"]].set_visible(False)
        if panel_index == 0:
            axis.set_ylabel("Scheduling time (µs, log)")

        for bar, status, value in zip(bars, statuses, times):
            if math.isfinite(value):
                continue
            bar.set_facecolor("white")
            bar.set_hatch("///")
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                floor * 1.2,
                "TO" if "timeout" in status else "N/A",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=TICK_SIZE - 1,
            )

        ratio_axis = axis.twinx()
        ratio_axis.axhline(
            100,
            color="#555555",
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            zorder=1,
        )
        ratio_axis.plot(
            x,
            efficiencies,
            color="#111111",
            marker="D",
            markersize=4.8,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.1,
            zorder=4,
        )
        ratio_axis.set_ylim(0, 110)
        ratio_axis.set_yticks([0, 50, 100])
        ratio_axis.spines[["top", "left"]].set_visible(False)
        if panel_index == len(COLLECTIVES) - 1:
            ratio_axis.set_ylabel("Bound efficiency (%)")
        else:
            ratio_axis.set_yticklabels([])

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure.legend(
        handles=[
            Patch(facecolor="#A9A9A9", edgecolor="#333333", label="Scheduling time"),
            Line2D(
                [0], [0], color="#111111", marker="D", markerfacecolor="white",
                markersize=4.8, linewidth=1.1, label="Bound efficiency",
            ),
            Line2D(
                [0], [0], color="#555555", linestyle=(0, (3, 2)),
                linewidth=0.9, label="Theoretical bound",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    figure.subplots_adjust(left=0.075, right=0.93, bottom=0.15, top=0.80, wspace=0.24)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    figure.savefig(
        stem.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.03
    )
    plt.close(figure)
    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {stem.with_suffix('.png')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if not arguments.input.is_file():
        raise SystemExit(f"input TSV not found: {arguments.input}")
    plot(arguments.input, arguments.output)
