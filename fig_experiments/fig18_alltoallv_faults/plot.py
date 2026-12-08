#!/usr/bin/env python3
"""AllToAllV fault sensitivity on the 4x8 OLMoE prefill (batch 16, layer 1) matrix.

Every single node and physical-link failure plus the multi-fault groups (two links, two
nodes, clustered 2x2 region; five placements each), from the results of ``run.py``.
Effective bandwidth = delivered remote volume (demands between surviving cards) / makespan.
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
from results_data import fault_patterns  # noqa: E402

MATRIX = ae.DATA / "olmoe_alltoallv_4x8/olmoe_prefill_bs16_layer01_dispatch.csv"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig18_alltoallv_faults.pdf"
DEFAULT_FONT = style.font()
FIGURE_SIZE = (7.15, 2.55)
DISPLAY_NAMES = {"mpiring": "Ring", "pairwise4": "Pairwise", "bald": "BALD", "bald_bt": "BALD-BT", "water": "Water"}
METHOD_ORDER = ("pairwise4", "mpiring", "bald", "bald_bt", "water")
METHOD_STYLES = {"pairwise4": ("#0072B2", "d", 4.8), "mpiring": ("#009E73", "s", 4.5), "bald": ("#882255", "*", 6.0),
                 "bald_bt": ("#AA4499", "p", 5.5), "water": ("#E63946", "P", 5.0)}


def _configure(font_family):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont, fontManager
    fontManager.addfont(findfont(FontProperties(family=font_family), fallback_to_default=False))
    plt.rcParams.update({"font.family": font_family, "font.sans-serif": [font_family], "font.size": 14, "axes.labelsize": 15,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "axes.linewidth": 0.8,
                         "lines.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False})
    return plt


def _save(figure, output: Path):
    output = output.expanduser().resolve(); stem = output.with_suffix("") if output.suffix else output
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png"); pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf, bbox_inches="tight", pad_inches=0.04); figure.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.04)
    return pdf, png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--font-family", default=DEFAULT_FONT)
    args = ap.parse_args()
    with MATRIX.open(newline="") as handle:
        matrix = [[int(v) for v in row[1:]] for row in list(csv.reader(handle))[1:]]
    n = len(matrix)

    def volume(failed_nodes):
        dead = set(failed_nodes)
        return sum(matrix[s][d] for s in range(n) for d in range(n) if s != d and s not in dead and d not in dead)
    data = fault_patterns("atv4x8")
    rows = []   # Single-fault measurements for the shared plotting helper.
    for pattern, methods in data.items():
        kind = next(iter(methods.values()))["kind"]
        if kind not in ("node", "link"):
            continue
        for method, rec in methods.items():
            bw = volume(rec["failed_nodes"]) / rec["sim_time_ns"]    # bytes/ns = GB/s
            rows.append(dict(method=method, fault_type=kind, failed_nodes=rec["failed_nodes"][0] if kind == "node" else "",
                             failed_links=f"{rec['failed_links'][0][0]}-{rec['failed_links'][0][1]}" if kind == "link" else "",
                             effective_bandwidth_gb_s=bw))
    plt = _configure(args.font_family)
    from failure_sections import plot_failure
    plot_failure(plt, rows, series_suite="none", pattern_suite="atv4x8", series_methods=(), method_order=METHOD_ORDER,
                 display_names=DISPLAY_NAMES, method_styles=METHOD_STYLES, figure_size=FIGURE_SIZE, mark_every_divisor=12,
                 y_padding=1.12, y_max=None, output=args.output, save=_save,
                 bandwidth_of=lambda rec: volume(rec["failed_nodes"]) / rec["sim_time_ns"])


if __name__ == "__main__":
    main()
