#!/usr/bin/env python3
"""Standalone paper plotter for the fault-free 5x9 AllGather size sweep.

This file intentionally owns every parameter that affects ``synthetic_ag``:
the selected algorithms, colors, markers, marker sizes, typography, figure
geometry, highlighted 64 MB--2 GB region, rectangular zoom callout, and export
settings.  It reuses only the production AllGather result parser and analytical
bound implementation from ``app/allgather_algorithms/synthetic_pic.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from collections import defaultdict
from pathlib import Path


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402

REPOSITORY_ROOT = ae.SRC
DEFAULT_FONT = style.font()
DEFAULT_RUN_ROOT = ae.RESULTS / "fig11_allgather_sizes"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig11_allgather_sizes.pdf"

DISPLAY_NAMES = {
    "mpiring": "Ring",
    "twodring": "2D Ring",
    "ringbiodd": "RingBiodd",
    "multitree": "MultiTree",
    "tidalmesh": "TidalMesh",
    "tacos": "TACOS",
    "bald": "BALD",
    "bald_bt": "BALD-BT",
    "wave": "Wave",
    "wheel": "Wheel",
    "teccl": "TECCL",
}

# This tuple is both an include-list and the legend/plot order.  TECCL is
# silently omitted when its result rows are absent.
METHOD_ORDER = (
    "mpiring",
    "twodring",
    "ringbiodd",
    "multitree",
    "tidalmesh",
    "tacos",
    "bald",
    "bald_bt",
    "wave",
    "wheel",
    "teccl",
)

METHOD_STYLES = {
    # method: (line color, marker, marker size)
    "mpiring": ("#009E73", "s", 4.5),
    "twodring": ("#56B4E9", "v", 5.0),
    "ringbiodd": ("#0072B2", "D", 4.5),
    "multitree": ("#CC79A7", "^", 5.0),
    "tidalmesh": ("#E69F00", "P", 5.0),
    "tacos": ("#999999", "X", 4.5),
    "bald": ("#882255", "*", 6.0),
    "bald_bt": ("#AA4499", "p", 5.5),
    "wave": ("#117733", "o", 6.0),
    "wheel": ("#D55E00", "h", 5.0),
    "teccl": ("#D0007F", "^", 5.5),
}

# Rectangular source highlight and zoom callout.  ``callout_bounds`` uses axes
# fractions in the form (left, bottom, width, height).
SYNTHETIC_ZOOM = {
    "start_size_kb": 64 * 1024,
    "zoom_floor_ratio": 0.9,
    "zoom_ceiling_ratio": 1.015,
    "source_x_padding": 0.28,
    "callout_bounds": (0.41, 0.08, 0.56, 0.36),
    "border_color": "#3E00B0",
    "source_fill_color": "#F7C4CD",
    "source_fill_alpha": 0.16,
    "callout_face_color": "#FFFFFF",
    "border_linewidth": 1.35,
    "border_linestyle": (0, (4, 2)),
    "connector_color": "#3E00B0",
    "connector_linewidth": 0.9,
    "connector_linestyle": ":",
    "marker_scale": 0.72,
    "tick_fontsize": 12.0,
}


def _load_result_parser():
    path = REPOSITORY_ROOT / "app/allgather_algorithms/synthetic_pic.py"
    module_name = "paper_standalone_ag_synthetic_parser"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load AllGather result parser: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _configure_matplotlib(font_family: str):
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
            f"{font_family!r} is required for the paper figure"
        ) from error
    fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "font.size": 16,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def _manifest(run_root: Path) -> Path:
    manifest = run_root.expanduser().resolve() / "manifests/all.tsv"
    if not manifest.is_file():
        raise SystemExit(f"manifest not found: {manifest}")
    return manifest


def _selected_methods(methods) -> list[str]:
    available = set(methods)
    return [method for method in METHOD_ORDER if method in available]


def _size_label(size_kb: float) -> str:
    if size_kb < 1024:
        return f"{size_kb:g}KB"
    if size_kb < 1024 * 1024:
        return f"{size_kb / 1024:g}MB"
    return f"{size_kb / (1024 * 1024):g}GB"


def _save(fig, output: Path) -> tuple[Path, Path]:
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


def _read_results(
    run_root: Path,
) -> tuple[list[dict[str, object]], dict[float, float]]:
    manifest = _manifest(run_root)
    parser = _load_result_parser()
    result_files, _missing = parser.manifest_result_files(manifest, 1.0)
    parsed = parser.scan_result_files(result_files)
    rows: list[dict[str, object]] = []
    bounds: dict[float, float] = {}
    for config, methods in parsed.items():
        backend, mesh_rows, mesh_cols, bandwidth, latency, frequency = config
        for method, values in methods.items():
            for size, sim_time in values.items():
                rows.append(
                    {
                        "method": method,
                        "mesh": f"{mesh_rows}x{mesh_cols}",
                        "backend": backend,
                        "data_kb": float(size),
                        "effective_bandwidth_gb_s": (
                            parser.compute_bandwidth_gb_s(size, sim_time)
                        ),
                    }
                )
                bounds[float(size)] = parser.compute_optimal_bandwidth_gb_s(
                    size,
                    mesh_rows,
                    mesh_cols,
                    float(bandwidth),
                    float(latency) / float(frequency),
                )
    return rows, bounds


def _add_zoom_callout(
    axis,
    sizes: list[float],
    positions: list[int],
    by_method: dict[str, dict[float, float]],
    bounds: dict[float, float],
) -> None:
    from matplotlib.colors import to_rgba
    from matplotlib.patches import ConnectionPatch, Rectangle
    from matplotlib.ticker import MaxNLocator

    start_size = float(SYNTHETIC_ZOOM["start_size_kb"])
    late = [
        (position, size)
        for position, size in zip(positions, sizes)
        if size >= start_size
    ]
    if len(late) < 2:
        return

    selected_methods = _selected_methods(by_method)
    late_values = [
        value
        for _position, size in late
        for method in selected_methods
        if (value := by_method[method].get(size)) is not None
    ]
    late_values.extend(
        value
        for _position, size in late
        if (value := bounds.get(size)) is not None
    )
    if not late_values:
        return

    y_max = max(late_values)
    y_min = y_max * float(SYNTHETIC_ZOOM["zoom_floor_ratio"])
    y_top = y_max * float(SYNTHETIC_ZOOM["zoom_ceiling_ratio"])
    first_position, _first_size = late[0]
    last_position, _last_size = late[-1]
    x_padding = float(SYNTHETIC_ZOOM["source_x_padding"])
    source_left = first_position - x_padding
    source_right = last_position + x_padding
    source = Rectangle(
        (source_left, y_min),
        width=source_right - source_left,
        height=y_top - y_min,
        facecolor=to_rgba(
            str(SYNTHETIC_ZOOM["source_fill_color"]),
            float(SYNTHETIC_ZOOM["source_fill_alpha"]),
        ),
        edgecolor=str(SYNTHETIC_ZOOM["border_color"]),
        linewidth=float(SYNTHETIC_ZOOM["border_linewidth"]),
        linestyle=SYNTHETIC_ZOOM["border_linestyle"],
        zorder=7,
    )
    axis.add_patch(source)

    inset = axis.inset_axes(SYNTHETIC_ZOOM["callout_bounds"], zorder=9)
    inset.set_facecolor(str(SYNTHETIC_ZOOM["callout_face_color"]))
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(str(SYNTHETIC_ZOOM["border_color"]))
        spine.set_linewidth(float(SYNTHETIC_ZOOM["border_linewidth"]))
        spine.set_linestyle(SYNTHETIC_ZOOM["border_linestyle"])
    inset.set_xlim(first_position - 0.35, last_position + 0.35)
    inset.set_ylim(y_min, y_top)

    for method in selected_methods:
        color, marker, marker_size = METHOD_STYLES.get(
            method,
            (None, "o", 4.2),
        )
        inset.plot(
            [position for position, _size in late],
            [
                by_method[method].get(size, math.nan)
                for _position, size in late
            ],
            color=color,
            marker=marker,
            markersize=(
                marker_size * float(SYNTHETIC_ZOOM["marker_scale"])
            ),
            markerfacecolor="white" if marker not in ("x", "+") else color,
            markeredgewidth=0.65,
            linewidth=1.0,
            zorder=2,
        )

    inset.plot(
        [position for position, _size in late],
        [bounds.get(size, math.nan) for _position, size in late],
        color=str(SYNTHETIC_ZOOM["border_color"]),
        linestyle=":",
        linewidth=1.35,
        zorder=2,
    )
    tick_indices = sorted({0, len(late) // 2, len(late) - 1})
    inset.set_xticks([late[index][0] for index in tick_indices])
    inset.set_xticklabels(
        [_size_label(late[index][1]) for index in tick_indices],
        rotation=0,
        ha="right",
    )
    inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.tick_params(
        axis="both",
        labelsize=float(SYNTHETIC_ZOOM["tick_fontsize"]),
        length=2.0,
        width=0.6,
        pad=1.5,
    )
    inset.grid(
        axis="y",
        color="#D0D0D0",
        linestyle=":",
        linewidth=0.45,
        zorder=0,
    )

    for source_x, target_x in (
        (source_left, 0.0),
        (source_right, 1.0),
    ):
        connector = ConnectionPatch(
            xyA=(source_x, y_min),
            coordsA=axis.transData,
            xyB=(target_x, 1.0),
            coordsB=inset.transAxes,
            color=str(SYNTHETIC_ZOOM["connector_color"]),
            linewidth=float(SYNTHETIC_ZOOM["connector_linewidth"]),
            linestyle=SYNTHETIC_ZOOM["connector_linestyle"],
            zorder=8,
        )
        axis.add_artist(connector)


def plot(run_root: Path, output: Path, font_family: str) -> None:
    plt = _configure_matplotlib(font_family)
    rows, bounds = _read_results(run_root)
    if not rows:
        raise SystemExit(f"no completed results found under {run_root}")

    sizes = sorted({float(row["data_kb"]) for row in rows})
    positions = list(range(len(sizes)))
    by_method: dict[str, dict[float, float]] = defaultdict(dict)
    for row in rows:
        by_method[str(row["method"])][float(row["data_kb"])] = float(
            row["effective_bandwidth_gb_s"]
        )
    # BALD with backtracking
    from results_data import series_bandwidth
    for size_key, value in series_bandwidth("synthetic_ag", "bald_bt").items():
        by_method["bald_bt"][float(size_key)] = value

    fig, axis = plt.subplots(figsize=(9, 4.5))
    for method in _selected_methods(by_method):
        color, marker, marker_size = METHOD_STYLES.get(
            method,
            (None, "o", 4.2),
        )
        axis.plot(
            positions,
            [by_method[method].get(size, math.nan) for size in sizes],
            label=DISPLAY_NAMES.get(method, method),
            color=color,
            marker=marker,
            markersize=marker_size,
            markerfacecolor="white" if marker not in ("x", "+") else color,
            markeredgewidth=0.9,
        )
    axis.plot(
        positions,
        [bounds.get(size, math.nan) for size in sizes],
        color="#B00020",
        linestyle=":",
        linewidth=2.2,
        label="Corner-link bound",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(
        [_size_label(size) for size in sizes],
        rotation=30,
        ha="right",
    )
    axis.set_xlim(-0.35, len(sizes) - 0.65)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Message Size")
    axis.set_ylabel("Effective bandwidth (GB/s)")
    axis.grid(axis="y", color="#D0D0D0", linestyle=":", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=5,
        frameon=False,
        handlelength=1.7,
        handletextpad=0.35,
        columnspacing=0.75,
        labelspacing=0.3,
    )
    fig.tight_layout()
    _add_zoom_callout(axis, sizes, positions, by_method, bounds)
    pdf_path, png_path = _save(fig, output)
    plt.close(fig)
    print(f"Read {len(rows)} completed rows from {_manifest(run_root)}")
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the standalone AllGather synthetic paper figure."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="Unified fault-free AllGather run directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="PDF output; a same-stem 400-DPI PNG is also written.",
    )
    parser.add_argument(
        "--font-family",
        default=DEFAULT_FONT,
        help=f"Paper font family (default: {DEFAULT_FONT}).",
    )
    args = parser.parse_args()
    plot(args.run_root, args.output, args.font_family)


if __name__ == "__main__":
    main()
