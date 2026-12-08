#!/usr/bin/env python3
"""Fig. 22: AllGather, AllToAll and AllToAllV on the TPU v5e 4x4 slice with two failed links.

Per data size (AllToAllV: the two OLMoE matrices) every method has three bars: the link-level
prediction, the BookSim prediction and the measured TPU time of the same schedule.
The adaptive-routing policies (FATE, SWAP; best of three seeds) exist in BookSim
only and get one hatched bar each.

Input: ``results/tpu/fig22/table.csv`` written by ``fig_experiments/fig22_tpu_validation/merge.py`` (see fig_experiments/common/tpu/README.md).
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

DEFAULT_INPUT = ae.RESULTS / "tpu/fig22/table.csv"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig22_tpu_validation.pdf"
FIGURE_SIZE = (7.15, 2.45)
COLLECTIVES = ("allgather", "alltoall", "alltoallv")
SIZES = {"allgather": (("131072", "128 MB"), ("1048576", "1 GB")),
         "alltoall": (("131072", "128 MB"), ("1048576", "1 GB")),
         "alltoallv": (("prefill_bs16", "prefill b16"), ("decode_bs1024", "decode b1024"))}
METHODS = {"allgather": (("wheel", "Wheel", "#D62728"), ("bald", "BALD", "#1F77B4"), ("mpiring", "Ring", "#7F7F7F")),
           "alltoall": (("water", "Water", "#D62728"), ("bald", "BALD", "#1F77B4"), ("at_mpiring", "Ring", "#7F7F7F")),
           "alltoallv": (("water", "Water", "#D62728"), ("bald", "BALD", "#1F77B4"), ("v_pairwise4", "Pairwise", "#2CA02C"), ("v_mpiring", "Ring", "#7F7F7F"))}
LEGEND_METHODS = (("Wheel / Water", "#D62728"), ("BALD", "#1F77B4"), ("Pairwise", "#2CA02C"), ("Ring", "#7F7F7F"))
ADAPTIVE = (("fate", "FATE", "#9467BD"), ("swap", "SWAP", "#8C564B"))
PLATFORMS = (("meshsim", "BusyBarn", 1.0), ("booksim", "BookSim", 0.65), ("tpu", "TPU v5e", 0.3))   # alpha = platform
TITLES = {"allgather": "AllGather", "alltoall": "AllToAll", "alltoallv": "AllToAllV (OLMoE)"}


def _configure(font_family):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": font_family, "font.sans-serif": [font_family], "font.size": 14, "axes.labelsize": 14,
                         "axes.titlesize": 15, "xtick.labelsize": 14, "ytick.labelsize": 13, "legend.fontsize": 14,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False})
    return plt


def load(path: Path, collective: str) -> dict:
    """{(workload, method): {meshsim, booksim, tpu}} in ms (0 = no value)."""
    out = {}
    with path.open(newline="") as handle:
        for r in csv.DictReader(handle):
            if r["collective"] == collective:
                out[(r["workload"], r["method"])] = dict(meshsim=float(r["link_model_ms"] or 0), booksim=float(r["booksim_ms"] or 0),
                                                         tpu=float(r["tpu_ms"] or 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--font-family", default=style.font())
    args = ap.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"{args.input} not found: follow fig_experiments/common/tpu/README.md (generate, measure, merge) first")
    plt = _configure(args.font_family)
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from matplotlib.transforms import ScaledTranslation
    figure, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE,
                               gridspec_kw={"left": 0.085, "right": 0.995,
                                            "bottom": 0.22, "top": 0.61,
                                            "wspace": 0.32, "width_ratios": (3, 3, 3)})
    for axis, collective in zip(axes, COLLECTIVES):
        data = load(args.input, collective)
        sizes = tuple(sz for sz in SIZES[collective] if any((sz[0], m) in data for m, _l, _c in METHODS[collective]))
        methods = [m for m in METHODS[collective] if any((k, m[0]) in data for k, _l in sizes)]
        n_bars = 3 * len(methods) + len(ADAPTIVE)
        width = 0.84 / n_bars
        for g, (size_key, _size_label) in enumerate(sizes):
            slot = 0
            for method, _label, color in methods:
                d = data.get((size_key, method))
                for plat, _plabel, alpha in PLATFORMS:
                    x = g - 0.42 + (slot + 0.5) * width
                    if d and d[plat] > 0:
                        axis.bar(x, d[plat], width=width, color=color, alpha=alpha, edgecolor="#333333", linewidth=0.3, zorder=2)
                    slot += 1
            for routing, _label, color in ADAPTIVE:
                d = data.get((size_key, routing))
                x = g - 0.42 + (slot + 0.5) * width
                if d:
                    axis.bar(x, d["booksim"], width=width, color=color, alpha=0.65, edgecolor="#333333", linewidth=0.3, hatch="///", zorder=2)
                slot += 1
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}")); axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xticks(range(len(sizes))); axis.set_xticklabels([label.replace(" MB", "M").replace(" GB", "G") for _k, label in sizes])
        for tick in axis.get_xticklabels():
            if tick.get_text() == "prefill b16":
                tick.set_transform(tick.get_transform() +
                                   ScaledTranslation(-12 / 72, 0, figure.dpi_scale_trans))
        axis.set_title(TITLES[collective], pad=3)
        axis.grid(axis="y", which="major", linestyle=":", linewidth=0.5, alpha=0.6); axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(-0.5, len(sizes) - 0.5)
    axes[0].set_ylabel("Time (ms)", labelpad=3)
    algorithm_handles = [Patch(facecolor=c, edgecolor="#333333", label=l)
                         for l, c in LEGEND_METHODS] + \
                        [Patch(facecolor=c, edgecolor="#333333", hatch="///",
                               alpha=0.65, label=f"{l}*") for _m, l, c in ADAPTIVE]
    platform_handles = [Patch(facecolor="#444444", alpha=a, edgecolor="#333333", label=l)
                        for _p, l, a in PLATFORMS]
    legend_style = dict(frameon=True, fancybox=False, framealpha=1,
                        edgecolor="#555555", handlelength=1.0,
                        columnspacing=0.65, handletextpad=0.35, borderpad=0.25,
                        borderaxespad=0)
    figure.legend(handles=algorithm_handles, loc="upper center",
                  bbox_to_anchor=(0.53, 0.995), ncol=len(algorithm_handles),
                  **{**legend_style, "frameon": False})
    figure.legend(handles=platform_handles, loc="upper center",
                  bbox_to_anchor=(0.36, 0.825), ncol=3, **legend_style)
    figure.text(0.70, 0.755, "* BookSim only", ha="left", va="center", fontsize=13)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
