#!/usr/bin/env python3
"""Fig. 17: OLMoE AllToAllV dispatch bandwidth by phase, from the results of ``run.py``."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402
from results_data import records  # noqa: E402

RESULT_NAME = "fig17_alltoallv_olmoe"
DEFAULT_RUN_ROOT = ae.RESULTS / RESULT_NAME
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig17_alltoallv_olmoe.pdf"
DEFAULT_FONT = style.font()
BATCH_SIZES = {"prefill": 16, "decode": 1024}

METHOD_ORDER = ("pairwise4", "mpiring", "bald", "bald_bt", "water")
DISPLAY_NAMES = {
    "mpipairwise": "Pairwise (1-round sync)",
    "pairwise4": "Pairwise",
    "mpiring": "Ring",
    "bald": "BALD",
    "bald_bt": "BALD-BT",
    "water": "Water",
}
METHOD_STYLES = {
    # method: (color, marker, marker size, line style)
    "mpipairwise": ("#6A0572", "<", 5.5, "-"),
    "pairwise4": ("#0072B2", "d", 5.1, "-"),
    "mpiring": ("#009E73", "s", 4.9, "-"),
    "bald": ("#882255", "*", 6.8, "-"),
    "bald_bt": ("#AA4499", "p", 6.0, "-"),
    "water": ("#E63946", "P", 5.7, "-"),
}
BOUND_STYLE = {
    "color": "#333333",
    "linestyle": (0, (3, 2)),
    "linewidth": 1.6,
    "label": "Traffic bound",
}
FIGURE_SIZE = (7.15, 2.55)
MARK_EVERY = 1


def configure_matplotlib(font_family: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont, fontManager

    try:
        font_path = findfont(
            FontProperties(family=font_family),
            fallback_to_default=False,
        )
    except ValueError as error:
        raise SystemExit(
            f"{font_family!r} is required for this paper figure"
        ) from error
    fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "font.size": 14,
            "axes.labelsize": 15,
            "axes.titlesize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 13,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def read_rows() -> list[dict[str, object]]:
    """One row per (matrix, method).  The bound of a matrix is the cut bound printed by the
    Water planner: bound_bits / link bandwidth + link latency."""
    completed = records(RESULT_NAME)
    bounds = {r["case_id"]: r["bound_bits"] for r in completed if r["method"] == "water" and r.get("bound_bits")}
    rows = []
    for r in completed:
        phase, layer = r["case_id"].rsplit("_", 1)
        bound_bits = bounds.get(r["case_id"])
        rows.append({
            "layer": int(layer), "phase": phase, "method": r["method"],
            "bandwidth": float(r["bandwidth_GBps"]), "routed_bits": int(r["routed_bits"]),
            "bound_time_ns": bound_bits / ae.BANDWIDTH_GBPS + ae.LATENCY_CYCLES / ae.FREQUENCY_GHZ if bound_bits else None,
        })
    return rows


def bound_bandwidth(row: dict[str, object]) -> float | None:
    bound_time = row["bound_time_ns"]
    if bound_time is None or float(bound_time) <= 0:
        return None
    return int(row["routed_bits"]) / 8 / float(bound_time)


def save_figure(fig, output: Path) -> tuple[Path, Path]:
    output = output.expanduser().resolve()
    stem = output.with_suffix("") if output.suffix else output
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    return pdf_path, png_path


def plot(run_root: Path, output: Path, font_family: str) -> None:
    plt = configure_matplotlib(font_family)
    batch_sizes = BATCH_SIZES
    rows, incomplete = read_rows(), 0
    if not rows:
        raise SystemExit(f"no completed rows found under {run_root}")
    layers = sorted({int(row["layer"]) for row in rows})
    methods_present = {str(row["method"]) for row in rows}
    methods = [
        method for method in METHOD_ORDER if method in methods_present
    ]
    bandwidths: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    bounds: dict[str, dict[int, float]] = defaultdict(dict)
    for row in rows:
        phase = str(row["phase"])
        layer = int(row["layer"])
        method = str(row["method"])
        bandwidths[phase, method][layer] = float(row["bandwidth"])
        if method == "water":
            value = bound_bandwidth(row)
            if value is not None:
                bounds[phase][layer] = value

    fig, axes = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        sharey=True,
        gridspec_kw={"wspace": 0.06},
    )
    phase_labels = (
        ("prefill", f"Prefill (bs={batch_sizes['prefill']})"),
        ("decode", f"Decode (bs={batch_sizes['decode']})"),
    )
    for axis, (phase, label) in zip(axes, phase_labels):
        for method in methods:
            color, marker, marker_size, line_style = METHOD_STYLES[method]
            axis.plot(
                layers,
                [
                    bandwidths[phase, method].get(layer, math.nan)
                    for layer in layers
                ],
                label=DISPLAY_NAMES[method],
                color=color,
                marker=marker,
                markersize=marker_size,
                markevery=MARK_EVERY,
                markerfacecolor=(
                    "white" if marker not in ("x", "+", "*") else color
                ),
                markeredgewidth=0.9,
                linestyle=line_style,
                zorder=3,
            )
        axis.plot(
            layers,
            [bounds[phase].get(layer, math.nan) for layer in layers],
            **BOUND_STYLE,
            zorder=2,
        )
        axis.set_xlabel(label)
        axis.set_ylim(bottom=0)
        axis.grid(
            axis="y",
            color="#D0D0D0",
            linestyle=":",
            linewidth=0.65,
            zorder=0,
        )
        axis.spines[["top", "right"]].set_visible(False)

    for axis in axes:
        axis.set_xticks([1, 4, 8, 12, 16])
    axes[0].set_yticks([0, 1000, 2000, 3000])
    fig.supxlabel("OLMoE MoE layer index", y=0.02)
    fig.supylabel("Effective bandwidth (GB/s)", x=0.008)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels),
        frameon=False,
        handlelength=1.7,
        handletextpad=0.35,
        columnspacing=0.75,
    )
    fig.subplots_adjust(top=0.87, bottom=0.30, left=0.125, right=0.995)
    pdf_path, png_path = save_figure(fig, output)
    plt.close(fig)
    print(f"Read {len(rows)} completed rows; omitted {incomplete} incomplete")
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font-family", default=DEFAULT_FONT)
    args = parser.parse_args()
    plot(
        args.run_root.expanduser().resolve(),
        args.output,
        args.font_family,
    )


if __name__ == "__main__":
    main()
