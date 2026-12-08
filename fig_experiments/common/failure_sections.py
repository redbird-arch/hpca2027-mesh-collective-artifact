"""Shared drawing of the failure figures (Figs. 12, 15 and 18).

Sections on the x-axis: every single node failure (N), every single physical-link
failure (L), then the multi-fault groups: two failed links (2L), two failed nodes (2N)
and a clustered 2x2 node region (C), five placements each.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

from results_data import fault_patterns, multi_fault_sections, series_bandwidth

SECTION_GAP = 10
MAX_X_TICKS_PER_SECTION = 3
REGION_COLORS = ("#F4F4F4", "#EAF2F8", "#F4F4F4", "#EAF2F8", "#F4F4F4")
REGION_ALPHA = 0.34
SEPARATOR_COLOR = "#777777"


def _fault_position(row, fault_type):
    if fault_type == "node":
        return int(str(row["failed_nodes"]))
    return tuple(sorted(int(v) for v in re.findall(r"\d+", str(row["failed_links"]))))


def _series_position(key):
    if key.startswith("node_"):
        return "node", int(key.split("_")[1])
    if key.startswith("link_"):
        return "link", tuple(sorted(int(v) for v in key.split("_")[1:]))
    return None, None


SMALL_SPACING = 3.0   # x distance between the points of a short (multi-fault) section


def _spacing(count):
    return SMALL_SPACING if count <= 8 else 1.0


def _ticks(count, offset, prefix):
    if not count:
        return [], []
    if count <= 8:   # the short multi-fault sections: one centred label, no per-index ticks
        return [offset + (count - 1) * SMALL_SPACING / 2], [prefix]
    step = max(1, math.ceil((count - 1) / (MAX_X_TICKS_PER_SECTION - 1)))
    idx = list(range(0, count, step))
    if idx[-1] != count - 1:
        idx.append(count - 1)
    return [offset + i for i in idx], [f"{prefix}{i}" for i in idx]


def plot_failure(plt, complete, *, series_suite, pattern_suite, series_methods, method_order, display_names,
                 method_styles, figure_size, mark_every_divisor, y_padding, y_max, output, save, bandwidth_of=None):
    """Draw the figure using single-fault rows with fault_type and effective_bandwidth_gb_s."""
    node_positions = sorted({_fault_position(r, "node") for r in complete if r["fault_type"] == "node"})
    link_positions = sorted({_fault_position(r, "link") for r in complete if r["fault_type"] == "link"})
    node_index = {p: i for i, p in enumerate(node_positions)}
    link_index = {p: i for i, p in enumerate(link_positions)}
    # values[method][section][index] = GB/s
    values = defaultdict(lambda: defaultdict(dict))
    for r in complete:
        if r["fault_type"] == "node":
            values[str(r["method"])]["node"][node_index[_fault_position(r, "node")]] = float(r["effective_bandwidth_gb_s"])
        else:
            values[str(r["method"])]["link"][link_index[_fault_position(r, "link")]] = float(r["effective_bandwidth_gb_s"])
    for method in series_methods:          # BALD-BT, per-hop Water: same single-fault cases from the series
        for key, value in series_bandwidth(series_suite, method).items():
            kind, pos = _series_position(key)
            if kind == "node" and pos in node_index:
                values[method]["node"][node_index[pos]] = value
            elif kind == "link" and pos in link_index:
                values[method]["link"][link_index[pos]] = value
    patterns = fault_patterns(pattern_suite)
    sections = [("node", "Node failures (N)", "N", len(node_positions)), ("link", "Physical-link failures (L)", "L", len(link_positions))]
    for kind, title, prefix, names in multi_fault_sections(pattern_suite):
        sections.append((kind, title, prefix, len(names)))
        for i, name in enumerate(names):
            for method, rec in patterns.get(name, {}).items():
                bw = bandwidth_of(rec) if bandwidth_of else rec.get("bandwidth_GBps")
                if bw:
                    values[method][kind][i] = float(bw)
    offsets = {}
    x = 0
    for kind, _title, _prefix, count in sections:
        offsets[kind] = x
        x += (count - 1) * _spacing(count) + 1 + SECTION_GAP
    x_end = x - SECTION_GAP
    present = [m for m in method_order if m in values]
    maximum = max(v for m in present for sec in values[m].values() for v in sec.values())

    figure, axis = plt.subplots(figsize=figure_size, constrained_layout=True)
    handles = {}
    for method in present:
        color, marker, marker_size = method_styles.get(method, (None, "o", 4.2))
        style = dict(color=color, marker=marker, markersize=marker_size,
                     markerfacecolor="white" if marker not in ("x", "+") else color, markeredgewidth=0.8)
        first = True
        for kind, _title, _prefix, count in sections:
            ys = [values[method][kind].get(i, math.nan) for i in range(count)]
            if all(math.isnan(v) for v in ys):
                continue
            line, = axis.plot([offsets[kind] + i * _spacing(count) for i in range(count)], ys,
                              markevery=max(1, count // mark_every_divisor) if count > 8 else 1,
                              label=display_names.get(method, method) if first else "_nolegend_", **style)
            if first:
                handles[method] = line; first = False
    upper = y_max if y_max is not None else maximum * y_padding
    ticks, labels = [], []
    for n, (kind, title, prefix, count) in enumerate(sections):
        width = (count - 1) * _spacing(count) + 1
        axis.axvspan(offsets[kind] - 0.5, offsets[kind] + width - 0.5, color=REGION_COLORS[n % len(REGION_COLORS)], alpha=REGION_ALPHA, zorder=-2)
        if n:
            axis.axvline(offsets[kind] - 0.5 - SECTION_GAP / 2, color=SEPARATOR_COLOR, linestyle=(0, (3, 2)), linewidth=1.0, zorder=1)
        t, l = _ticks(count, offsets[kind], prefix)
        ticks += t; labels += l
        if count > 8:
            axis.text(offsets[kind] + (width - 1) / 2, upper * 0.965, title, ha="center", va="top", color="#555555")
    axis.set_ylim(0.0, upper)
    axis.set_xlim(-0.5, x_end - 0.5)
    axis.set_xticks(ticks); axis.set_xticklabels(labels)
    axis.set_xlabel("Failure case index (N / L / 2L / 2N / C)")
    axis.set_ylabel("Effective bandwidth (GB/s)")
    axis.grid(axis="y", color="#D0D0D0", linestyle=":", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    ordered = [m for m in method_order if m in handles]
    figure.legend([handles[m] for m in ordered], [display_names.get(m, m) for m in ordered], loc="lower center",
                  bbox_to_anchor=(0.5, 0.95), ncol=6, frameon=False, handlelength=1.7, handletextpad=0.35, columnspacing=0.75, labelspacing=0.3)
    figure.canvas.draw()
    figure.set_layout_engine("none")
    pdf_path, png_path = save(figure, output)
    plt.close(figure)
    print(f"Sections: {[(k, c) for k, _, _, c in sections]}; methods: {ordered}")
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
