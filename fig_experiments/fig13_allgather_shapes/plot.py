#!/usr/bin/env python3
"""Plot 1 GB AllGather ordered-mesh shape sensitivity.

This paper script is standalone: the algorithm selection and every display
parameter live here.  It reuses only the production result parser and
corner-link-bound calculation.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402

REPOSITORY_ROOT = ae.SRC
DEFAULT_RUN_ROOT = ae.RESULTS / "fig13_allgather_shapes"
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig13_allgather_shapes.pdf"
DEFAULT_FONT = style.font()

# Paper-level controls.
FIGURE_SIZE = (7.15, 2.55)
FONT_SIZE = 14
AXIS_LABEL_SIZE = 15
TICK_LABEL_SIZE = 14
COLORBAR_LABEL_SIZE = 14
MISSING_COLOR = "#D9D9D9"
GROUP_SEPARATOR_COLOR = "#FFFFFF"
GROUP_SEPARATOR_WIDTH = 0.7
HEATMAP_MIN = 0.0
HEATMAP_MAX = 1.0
MISSING_NOTE_SIZE = 11
LARGE_CELL_WIDTH = 4.0   # one large-shape column = this many ordered-shape columns
LARGE_TICK_SIZE = 11

# Retain Viridis while assigning its yellow range to near-bound algorithms.
# Values below the yellow threshold use a steeper curve for visible contrast.
COLORMAP = "viridis"
COLORMAP_SAMPLES = 4096
PERFECT_YELLOW = "#FFFF00"
YELLOW_START_EFFICIENCY = 0.994
YELLOW_START_POSITION = 0.92
LOW_RANGE_CONTRAST_EXPONENT = 3.0
COLORBAR_TICKS = (0.0, 0.5, 0.9, YELLOW_START_EFFICIENCY, 1.0)
COLORBAR_TICK_LABELS = ("0%", "50%", "90%", "99.4%", "100%")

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

# This is the exact include-list and order used by synthetic_ag_pic.py.
# Missing methods, including TECCL when it has not been run, are omitted.
METHOD_ORDER = (
    "mpiring",
    "twodring",
    "ringbiodd",
    "multitree",
    "tidalmesh",
    "tacos",
    "bald",
    "wave",
    "wheel",
    "teccl",
)


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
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
            f"{font_family!r} is required for the paper figures"
        ) from error
    fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "font.size": FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def _manifest(run_root: Path) -> Path:
    path = run_root.expanduser().resolve() / "manifests/all.tsv"
    if not path.is_file():
        raise SystemExit(f"manifest not found: {path}")
    return path


def _mesh_key(mesh: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)[xX](\d+)", mesh.strip())
    if match is None:
        raise ValueError(f"invalid mesh shape: {mesh!r}")
    return int(match.group(1)), int(match.group(2))


def _size_kb(value: str) -> int:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(kb|mb|gb)?", value.lower())
    if match is None:
        raise ValueError(f"invalid data size: {value!r}")
    scale = {None: 1, "kb": 1, "mb": 1024, "gb": 1024 * 1024}
    return int(float(match.group(1)) * scale[match.group(2)])


def _selected_methods(methods) -> list[str]:
    present = set(methods)
    return [method for method in METHOD_ORDER if method in present]


def _efficiency_scale(plt):
    import numpy as np
    from matplotlib.colors import FuncNorm, ListedColormap

    def forward(values):
        clipped = np.clip(values, HEATMAP_MIN, HEATMAP_MAX)
        lower = YELLOW_START_POSITION * np.power(
            clipped / YELLOW_START_EFFICIENCY,
            LOW_RANGE_CONTRAST_EXPONENT,
        )
        upper = YELLOW_START_POSITION + (
            (1.0 - YELLOW_START_POSITION)
            * (clipped - YELLOW_START_EFFICIENCY)
            / (HEATMAP_MAX - YELLOW_START_EFFICIENCY)
        )
        return np.ma.where(clipped <= YELLOW_START_EFFICIENCY, lower, upper)

    def inverse(values):
        clipped = np.clip(values, 0.0, 1.0)
        lower = YELLOW_START_EFFICIENCY * np.power(
            clipped / YELLOW_START_POSITION,
            1.0 / LOW_RANGE_CONTRAST_EXPONENT,
        )
        upper = YELLOW_START_EFFICIENCY + (
            (HEATMAP_MAX - YELLOW_START_EFFICIENCY)
            * (clipped - YELLOW_START_POSITION)
            / (1.0 - YELLOW_START_POSITION)
        )
        return np.ma.where(clipped <= YELLOW_START_POSITION, lower, upper)

    colors = plt.colormaps[COLORMAP].resampled(COLORMAP_SAMPLES)(
        np.linspace(0.0, 1.0, COLORMAP_SAMPLES)
    )
    colors[-1, :3] = (1.0, 1.0, 0.0)
    colormap = ListedColormap(colors, name="accelerated_viridis")
    colormap.set_bad(MISSING_COLOR)
    normalization = FuncNorm(
        (forward, inverse),
        vmin=HEATMAP_MIN,
        vmax=HEATMAP_MAX,
        clip=True,
    )
    return colormap, normalization


def _save(figure, output: Path) -> tuple[Path, Path]:
    output = output.expanduser().resolve()
    stem = output.with_suffix("") if output.suffix else output
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    figure.set_layout_engine("none")
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    figure.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    return pdf_path, png_path


def plot(run_root: Path, output: Path, font_family: str) -> None:
    import numpy as np

    sensitivity = _load_module(
        REPOSITORY_ROOT / "app/allgather_algorithms/sensitivity_pic.py",
        "paper_ag_shape_parser",
    )
    synthetic = _load_module(
        REPOSITORY_ROOT / "app/allgather_algorithms/synthetic_pic.py",
        "paper_ag_shape_bound",
    )
    manifest = _manifest(run_root)
    rows = sensitivity.read_rows(manifest)
    complete = [
        row
        for row in rows
        if row["status"] == "complete"
        and row["fault_type"] == "healthy"
        and str(row.get("case_id", "")).startswith("shape_")
        and row["effective_bandwidth_gb_s"] is not None
    ]
    if not complete:
        raise SystemExit(f"no completed shape results found in {manifest}")
    # BALD-BT rows
    import sys
    sys.path.insert(0, str(FIGURE_DIR))
    from results_data import series_bandwidth
    template = complete[0]
    for method in ("bald_bt",):
        for mesh_key, value in series_bandwidth("shape_ag", method).items():
            complete.append(dict(template, method=method, mesh=mesh_key, effective_bandwidth_gb_s=value))

    # the large shapes of the scalability study as extra columns
    from results_data import scalability_rows
    LARGE = ("7x12", "8x16", "16x16", "8x32", "16x32")
    name_map = {}
    for r in scalability_rows():
        if r["collective"] != "allgather" or r["mesh"] not in LARGE or r.get("pattern") != "healthy":
            continue
        complete.append(dict(template, method=name_map.get(r["method"], r["method"]), mesh=r["mesh"],
                             effective_bandwidth_gb_s=float(r["bandwidth_GBps"])))

    def _order(mesh):
        rows_, cols_ = _mesh_key(mesh)
        return (mesh in LARGE, LARGE.index(mesh) if mesh in LARGE else 0, rows_, cols_)
    meshes = sorted({str(row["mesh"]) for row in complete}, key=_order)
    methods = _selected_methods(str(row["method"]) for row in complete)
    if not methods:
        raise SystemExit("none of METHOD_ORDER has completed shape results")
    mesh_index = {mesh: index for index, mesh in enumerate(meshes)}
    method_index = {method: index for index, method in enumerate(methods)}
    values = np.full((len(methods), len(meshes)), np.nan)
    for row in complete:
        method = str(row["method"])
        if method not in method_index:
            continue
        mesh = str(row["mesh"])
        mesh_rows, mesh_cols = _mesh_key(mesh)
        bound = synthetic.compute_optimal_bandwidth_gb_s(
            _size_kb(str(row["data"])),
            mesh_rows,
            mesh_cols,
            float(row["bandwidth_gbps"]),
            float(row["latency_cycles"]) / float(row["frequency_ghz"]),
        )
        if bound > 0:
            values[method_index[method], mesh_index[mesh]] = (
                float(row["effective_bandwidth_gb_s"]) / bound
            )

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise SystemExit("no finite shape efficiencies were calculated")

    plt = _configure_matplotlib(font_family)
    colormap, normalization = _efficiency_scale(plt)

    # two panels, the 81 ordered shapes and the large shapes (widened)
    large_cols = [i for i, m in enumerate(meshes) if m in LARGE]
    base_cols = [i for i, m in enumerate(meshes) if m not in LARGE]
    base_values = values[:, base_cols]
    large_values = values[:, large_cols]
    figure, (axis, axis_large) = plt.subplots(
        1, 2,
        figsize=FIGURE_SIZE,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [len(base_cols), max(1, len(large_cols)) * LARGE_CELL_WIDTH]},
    )
    figure.get_layout_engine().set(w_pad=0.04, h_pad=0.04)
    image = axis.imshow(
        np.ma.masked_invalid(base_values),
        aspect="auto",
        interpolation="nearest",
        cmap=colormap,
        norm=normalization,
    )
    axis.set_yticks(range(len(methods)))
    axis.set_yticklabels([DISPLAY_NAMES[method] for method in methods])

    row_groups: dict[object, list[int]] = defaultdict(list)
    for index, col in enumerate(base_cols):
        mesh_rows, _mesh_cols = _mesh_key(meshes[col])
        row_groups[mesh_rows].append(index)
    ordered_groups = sorted(row_groups.items())
    axis.set_xticks(
        [sum(indices) / len(indices) for _rows, indices in ordered_groups]
    )
    axis.set_xticklabels([f"{rows}" for rows, _indices in ordered_groups], rotation=0, ha="center")
    for _rows, indices in ordered_groups[:-1]:
        axis.axvline(
            max(indices) + 0.5,
            color=GROUP_SEPARATOR_COLOR,
            linewidth=GROUP_SEPARATOR_WIDTH,
        )
    axis.set_xlabel("Mesh rows (2–10 columns each)")
    axis.set_ylabel("Algorithm")

    image_large = axis_large.imshow(
        np.ma.masked_invalid(large_values),
        aspect="auto",
        interpolation="nearest",
        cmap=colormap,
        norm=normalization,
    )
    axis_large.set_yticks(range(len(methods)))
    axis_large.set_yticklabels([])
    axis_large.tick_params(axis="y", length=0)
    axis_large.set_xticks(range(len(large_cols)))
    axis_large.set_xticklabels([meshes[c].replace("x", "×") for c in large_cols], rotation=90, ha="center", fontsize=LARGE_TICK_SIZE)
    for k in range(len(large_cols) - 1):
        axis_large.axvline(k + 0.5, color=GROUP_SEPARATOR_COLOR, linewidth=GROUP_SEPARATOR_WIDTH)
    axis_large.set_xlabel("Large")
    colorbar = figure.colorbar(
        image_large,
        ax=[axis, axis_large],
        pad=0.015,
        fraction=0.035,
        ticks=COLORBAR_TICKS,
    )
    colorbar.set_ticklabels(COLORBAR_TICK_LABELS)
    colorbar.set_label(
        "Corner-link efficiency",
        fontsize=COLORBAR_LABEL_SIZE,
        labelpad=5,
    )
    missing = int(np.isnan(values).sum())

    pdf_path, png_path = _save(figure, output)
    plt.close(figure)
    print(
        f"Read {len(complete)} completed rows; plotted "
        f"{len(methods)} selected methods × {len(meshes)} shapes; "
        f"missing cells={missing}"
    )
    print(f"Methods: {', '.join(methods)}")
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the standalone AllGather shape-sensitivity figure."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help="Shape-sensitivity run directory.",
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
