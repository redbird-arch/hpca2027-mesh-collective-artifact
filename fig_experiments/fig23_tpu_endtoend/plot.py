#!/usr/bin/env python3
"""Fig. 23: four end-to-end panels on the TPU v5e 4x4 slice: dense prefill b4 and MoE decode
b512 on the healthy slice, dense decode b32 and MoE prefill b16 with link 9-10 failed.

Per method a measured bar (left) and a modelled bar (right, hatched), each stacked compute
(bottom) + communication (top); the lines give the speedup over BALD.

Input: ``results/tpu/fig23/e2e.csv`` written by ``fig_experiments/fig23_tpu_endtoend/merge.py`` (see fig_experiments/common/tpu/README.md).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402

DEFAULT_INPUT = ae.RESULTS / "tpu/fig23/e2e.csv"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig23_tpu_endtoend.pdf"
FIGURE_SIZE = (7.15, 1.95)
COMPUTE_COLOR = "#72B7B2"
COMM_COLOR = "#F28E2B"
DENSE_HEALTHY = (("wheel", "Wheel"), ("bald", "BALD"), ("twodring", "2D Ring"), ("tidalmesh", "TidalMesh"), ("mpiring", "Ring"))
DENSE_LINK = (("wheel", "Wheel"), ("bald", "BALD"), ("tacos", "TACOS"), ("multitree", "MultiTree"), ("mpiring", "Ring"))
MOE = (("water", "Water"), ("bald", "BALD"), ("v_pairwise4", "Pairwise"), ("v_mpiring", "Ring"))
# (fault pattern, model, phase, batch, methods, panel title)
PANELS = (
    ("healthy", "qwen3_32b", "prefill", "4", DENSE_HEALTHY, "Dense prefill b4, healthy"),
    ("healthy", "qwen3_30b_a3b", "decode", "512", MOE, "MoE decode b512, healthy"),
    ("link9-10", "qwen3_32b", "decode", "32", DENSE_LINK, "Dense decode b32, failed link"),
    ("link9-10", "qwen3_30b_a3b", "prefill", "16", MOE, "MoE prefill b16, failed link"),
)


def _configure(font_family):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": font_family, "font.sans-serif": [font_family], "font.size": 11, "axes.labelsize": 12,
                         "axes.titlesize": 11.5, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False, "hatch.linewidth": 0.5})
    return plt


def load(data: Path):
    rows = {}
    with data.open() as f:
        for r in csv.DictReader(f):
            rows[(r["pattern"], r["model"], r["phase"], r["batch"], r["method"])] = {k: float(r[k]) for k in
                ("meas_compute_ms", "meas_comm_ms", "model_compute_ms", "model_comm_ms",
                 "meas_speedup_vs_bald", "model_speedup_vs_bald")}
    return rows


def plot(data: Path, output: Path, font_family: str):
    plt = _configure(font_family)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    rows = load(data)
    fig, axes = plt.subplots(1, 4, figsize=FIGURE_SIZE, gridspec_kw={"wspace": 0.30, "left": 0.07, "right": 0.935, "top": 0.63, "bottom": 0.22})
    width = 0.38
    for ax, (pattern, model, phase, batch, table, title) in zip(axes, PANELS):
        methods = [(k, l) for k, l in table if (pattern, model, phase, batch, k) in rows]
        for i, (key, _label) in enumerate(methods):
            r = rows[(pattern, model, phase, batch, key)]
            for dx, prefix, hatch in ((-width / 2, "meas", None), (width / 2, "model", "////")):
                c, m = r[f"{prefix}_compute_ms"] / 1e3, r[f"{prefix}_comm_ms"] / 1e3
                ax.bar(i + dx, c, width, color=COMPUTE_COLOR, edgecolor="#333333", linewidth=0.45, hatch=hatch)
                ax.bar(i + dx, m, width, bottom=c, color=COMM_COLOR, edgecolor="#333333", linewidth=0.45, hatch=hatch)
        twin = ax.twinx()
        xs = list(range(len(methods)))
        twin.plot(xs, [rows[(pattern, model, phase, batch, k)]["meas_speedup_vs_bald"] for k, _ in methods],
                  color="black", marker="o", markersize=2.8, linewidth=0.9, zorder=5)
        twin.plot(xs, [rows[(pattern, model, phase, batch, k)]["model_speedup_vs_bald"] for k, _ in methods],
                  color="black", marker="o", markersize=2.8, markerfacecolor="white", linewidth=0.9,
                  linestyle=(0, (3, 2)), zorder=5)
        twin.set_ylim(0.0, 1.5)
        twin.set_yticks((0.0, 0.5, 1.0, 1.5))
        twin.tick_params(length=2)
        if ax is axes[-1]:
            twin.set_ylabel("Speedup vs BALD")
        else:
            twin.set_yticklabels([])
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([l for _, l in methods], rotation=30, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", pad=1)
        ax.set_title(title.replace(", ", "\n"), pad=3, linespacing=1.0)
        ax.set_ylim(0, None)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
    axes[0].set_ylabel("Step time (s)")
    handles = [Patch(facecolor=COMPUTE_COLOR, edgecolor="#333333", linewidth=0.45, label="Compute"),
               Patch(facecolor=COMM_COLOR, edgecolor="#333333", linewidth=0.45, label="Communication"),
               Patch(facecolor="white", edgecolor="#333333", linewidth=0.45, label="measured (left bar)"),
               Patch(facecolor="white", edgecolor="#333333", linewidth=0.45, hatch="////", label="modelled (right bar)"),
               Line2D([0], [0], color="black", marker="o", markersize=2.8, linewidth=0.9, label="speedup measured"),
               Line2D([0], [0], color="black", marker="o", markersize=2.8, markerfacecolor="white", linewidth=0.9,
                      linestyle=(0, (3, 2)), label="speedup modelled")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2, labelspacing=0.2, borderaxespad=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {output.with_suffix('.pdf')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--font-family", default=style.font())
    args = ap.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"{args.input} not found: follow fig_experiments/common/tpu/README.md (generate, measure, merge) first")
    plot(args.input, args.output.expanduser().resolve(), args.font_family)


if __name__ == "__main__":
    main()
