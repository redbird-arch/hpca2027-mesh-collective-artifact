#!/usr/bin/env python3
"""Figs. 20 and 21: end-to-end time of the dense and the MoE model."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


FIGURE_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIGURE_DIR.parents[1]
RESULTS = Path(os.environ.get("AE_RESULTS", REPO_ROOT / "results")).resolve()
DEFAULT_INPUT = RESULTS / "fig20_21_endtoend" / "summary.csv"
DEFAULT_OUTPUT_DIR = RESULTS / "figures"

METHODS = {
    "dense": ("bald", "bald_bt", "wheel", "twodring", "tidalmesh"),
    "moe": ("bald", "bald_bt", "water", "pairwise4", "mpiring"),
}

METHOD_LABELS = {
    "bald": "BALD",
    "bald_bt": "BALD-BT",
    "wheel": "Wheel",
    "twodring": "2D Ring",
    "tidalmesh": "TidalMesh",
    "water": "Water",
    "pairwise4": "Pairwise",
    "mpiring": "Ring",
}

METHOD_KEYS = {
    "dense": "Bar order: BALD, BALD-BT, Wheel, 2D Ring, TidalMesh",
    "moe": "Bar order: BALD, BALD-BT, Water, Pairwise, Ring",
}

COMPONENTS = {
    "dense": (
        ("Computation", ("attention_compute_ns", "mlp_compute_ns"), "#72B7B2"),
        ("AllGather", ("allgather_ns",), "#F2CF5B"),
        ("ReduceScatter", ("reducescatter_ns",), "#F28E2B"),
    ),
    "moe": (
        ("Computation", ("attention_router_compute_ns", "expert_compute_ns"), "#72B7B2"),
        ("Dispatch AllToAllV", ("dispatch_alltoallv_ns",), "#F2CF5B"),
        ("Combine AllToAllV", ("combine_alltoallv_ns",), "#F28E2B"),
    ),
}

NUMERIC_FIELDS = {
    field
    for components in COMPONENTS.values()
    for _label, fields, _color in components
    for field in fields
} | {"total_ns", "communication_ns", "speedup_vs_bald"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in NUMERIC_FIELDS:
            row[key] = float(row[key]) if row.get(key) else 0.0
        row["batch_size"] = int(row["batch_size"])
    return rows


def component_value(row: dict, fields: tuple[str, ...]) -> float:
    return sum(float(row[field]) for field in fields)


def nice_primary_limit(maximum: float) -> tuple[float, float]:
    if maximum <= 3.0:
        step = 0.5
    elif maximum <= 6.0:
        step = 1.0
    else:
        step = 2.0
    limit = max(step * 2, math.ceil(maximum * 1.10 / step) * step)
    return limit, step


def group_order(rows: list[dict]) -> list[tuple[str, int, str]]:
    groups: list[tuple[str, int, str]] = []
    for phase in ("prefill", "decode"):
        batches = sorted({row["batch_size"] for row in rows if row["phase"] == phase})
        groups.extend(
            (phase, batch, f"{phase.capitalize()}\nBS={batch}")
            for batch in batches
        )
    return groups


def fault_note(rows: list[dict], kind: str) -> str:
    failed_rows = [row for row in rows if row["fault"] == "failed"]
    failed_link = next(
        (row.get("failed_link", "") for row in failed_rows if row.get("failed_link")),
        "",
    )
    note = f"FL: link {failed_link}" if failed_link else "FL: failed link"
    if kind == "dense":
        drained = next(
            (row for row in failed_rows if row["method"] == "tidalmesh"),
            None,
        )
        if drained and drained.get("topology_policy") == "drain_failed_stripe":
            note += (
                f"; TIDAMesh uses {drained['effective_mesh']} "
                f"(TP={drained['effective_parallel_degree']})"
            )
    else:
        note += "; Pairwise and Ring use sandwich routing"
    return note


def plot_kind(rows: list[dict], kind: str, output: Path) -> None:
    selected = [
        row for row in rows
        if row["kind"] == kind
        and not (row["phase"] == "decode" and row["batch_size"] == 8)
    ]
    methods = METHODS[kind]
    components = COMPONENTS[kind]
    groups = group_order(selected)
    lookup = {
        (row["phase"], row["batch_size"], row["fault"], row["method"]): row
        for row in selected
    }

    expected = {
        (phase, batch, fault, method)
        for phase, batch, _label in groups
        for fault in ("healthy", "failed")
        for method in methods
    }
    missing = sorted(expected - set(lookup))
    if missing:
        raise ValueError(f"missing {len(missing)} end-to-end rows: {missing[:4]}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 13,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Figure 12 uses one wide axis, three lower label tiers, and a secondary
    # communication-speedup line. Keep that structure for each collective.
    fig, primary = plt.subplots(figsize=(7.15, 2.55))
    secondary = primary.twinx()
    bar_width = 0.105
    method_gap = 0.018
    fault_gap = 0.095
    group_gap = 0.22
    current_x = 0.0
    first_bar: float | None = None
    last_bar = 0.0
    max_normalized_total = 0.0
    max_comm_speedup = 0.0
    group_spans: list[tuple[float, float, str]] = []
    fault_boundaries: list[float] = []
    group_boundaries: list[float] = []

    for group_index, (phase, batch, group_label) in enumerate(groups):
        group_start = current_x - method_gap / 2.0
        for fault_index, fault in enumerate(("healthy", "failed")):
            positions: list[float] = []
            speedups: list[float] = []
            baseline = lookup[(phase, batch, fault, "bald")]
            baseline_total = float(baseline["total_ns"])
            baseline_comm = float(baseline["communication_ns"])
            if baseline_total <= 0 or baseline_comm <= 0:
                raise ValueError(f"non-positive Bald timing for {phase}/BS{batch}/{fault}")

            for method in methods:
                row = lookup[(phase, batch, fault, method)]
                x = current_x
                first_bar = x if first_bar is None else first_bar
                last_bar = x
                positions.append(x)
                bottom = 0.0
                for _label, fields, color in components:
                    value = component_value(row, fields) / baseline_total
                    primary.bar(
                        x,
                        value,
                        bar_width,
                        bottom=bottom,
                        color=color,
                        edgecolor="#333333",
                        linewidth=0.45,
                        zorder=3,
                    )
                    bottom += value
                comm_speedup = baseline_comm / float(row["communication_ns"])
                speedups.append(comm_speedup)
                max_normalized_total = max(max_normalized_total, bottom)
                max_comm_speedup = max(max_comm_speedup, comm_speedup)
                primary.text(
                    x,
                    -0.025,
                    METHOD_LABELS[method],
                    transform=primary.get_xaxis_transform(),
                    rotation=90,
                    rotation_mode="anchor",
                    ha="right",
                    va="center",
                    fontsize=7.5,
                )
                current_x += bar_width + method_gap

            secondary.plot(
                positions,
                speedups,
                "o-",
                color="black",
                linewidth=1.0,
                markersize=2.5,
                zorder=5,
            )
            primary.text(
                float(np.mean(positions)),
                -0.44,
                "Fault-free" if fault == "healthy" else "FL",
                transform=primary.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10,
            )
            if fault_index == 0:
                fault_boundaries.append(current_x - method_gap / 2.0)
                current_x += fault_gap

        group_end = last_bar + bar_width + method_gap / 2.0
        group_spans.append((group_start, group_end, group_label))
        if group_index < len(groups) - 1:
            group_boundaries.append(current_x - method_gap / 2.0)
            current_x += group_gap

    for boundary in fault_boundaries:
        primary.axvline(
            boundary,
            color="#555555",
            linestyle=(0, (2, 2)),
            linewidth=0.55,
            ymin=-0.42,
            clip_on=False,
            zorder=1,
        )
    for boundary in group_boundaries:
        primary.axvline(
            boundary,
            color="black",
            linestyle=(0, (5, 3)),
            linewidth=0.7,
            ymin=-0.60,
            clip_on=False,
            zorder=1,
        )
    for start, end, label in group_spans:
        primary.text(
            (start + end) / 2.0,
            -0.60,
            label,
            transform=primary.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
        )

    assert first_bar is not None
    primary_limit, primary_step = nice_primary_limit(max_normalized_total)
    secondary_step = 0.4
    secondary_limit = max(
        1.6,
        math.ceil(max_comm_speedup * 1.10 / secondary_step) * secondary_step,
    )
    primary.set_xlim(first_bar - bar_width, last_bar + 2 * bar_width)
    primary.set_ylim(0.0, primary_limit)
    secondary.set_ylim(0.0, secondary_limit)
    primary.set_yticks(np.arange(0.0, primary_limit + primary_step / 2, primary_step))
    secondary.set_yticks(
        np.arange(0.0, secondary_limit + secondary_step / 2, secondary_step)
    )
    primary.set_ylabel("Norm. E2E Time")
    secondary.set_ylabel("Comm. Speedup")
    primary.set_xticks([])
    primary.yaxis.grid(
        True,
        linestyle="--",
        linewidth=0.45,
        color="#999999",
        alpha=0.75,
        zorder=0,
    )
    primary.set_axisbelow(True)

    handles = [
        Patch(facecolor=color, edgecolor="#333333", linewidth=0.45, label=label)
        for label, _fields, color in components
    ]
    handles.append(
        Line2D(
            [0], [0], color="black", marker="o", linewidth=1.0,
            markersize=2.5, label="Comm. speedup",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.5,
        borderpad=0.1,
    )
    fig.subplots_adjust(left=0.085, right=0.915, bottom=0.42, top=0.89)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    rows = read_rows(args.input.resolve())
    output_dir = args.output_dir.resolve()
    plot_kind(rows, "dense", output_dir / "fig20_endtoend_dense.pdf")
    plot_kind(rows, "moe", output_dir / "fig21_endtoend_moe.pdf")


if __name__ == "__main__":
    main()
