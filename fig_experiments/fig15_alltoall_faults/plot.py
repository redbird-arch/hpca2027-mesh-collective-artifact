#!/usr/bin/env python3
"""Plot absolute-bandwidth single-fault sensitivity for 5x7 AllToAll.

This paper script is intentionally standalone: all display parameters live
below, while the production synthetic parser remains the source of truth for
the run manifest and simulator result format.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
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
DEFAULT_RUN_ROOT = ae.RESULTS / "fig15_alltoall_faults"
DEFAULT_PAIRWISE_RUN_ROOT = None
DEFAULT_OUTPUT = ae.RESULTS / "figures/fig15_alltoall_faults.pdf"
DEFAULT_FONT = style.font()

# Paper-level controls.
FIGURE_SIZE = (7.15, 2.55)
FONT_SIZE = 14
AXIS_LABEL_SIZE = 15
TICK_LABEL_SIZE = 14
LEGEND_SIZE = 14
LINE_WIDTH = 1.6
MARK_EVERY_DIVISOR = 12
Y_AXIS_MIN = 0.0
Y_AXIS_MAX: float | None = None
AUTO_Y_PADDING = 1.12
SECTION_GAP = 8
MAX_X_TICKS_PER_SECTION = 4
NODE_REGION_COLOR = "#F4F4F4"
LINK_REGION_COLOR = "#EAF2F8"
REGION_ALPHA = 0.34
SEPARATOR_COLOR = "#777777"

DISPLAY_NAMES = {
    "mpipairwise": "Pairwise (1-round sync)",
    "pairwise4": "Pairwise",
    "mpiring": "Ring",
    "route_bypass": "Route Bypass",
    "route_perhop": "Route Per-Hop",
    "direct": "Direct",
    "key": "Key",
    "water": "Water",
    "pass": "Pass",
    "twodline": "2D Line",
    "calendar": "Calendar",
    "river": "River",
    "bald": "BALD",
    "bald_bt": "BALD-BT",
    "teccl": "TECCL",
}

# Edit this tuple to select or reorder algorithms. Missing data, including
# absent TECCL results, is ignored automatically.
METHOD_ORDER = (
    "pairwise4",
    "mpiring",
    "water",
    "twodline",
    "bald",
    "bald_bt",
    "teccl",
)

# method: (line color, marker, marker size)
METHOD_STYLES = {
    "mpipairwise": ("#6A0572", "<", 5.0),
    "pairwise4": ("#0072B2", "d", 4.8),
    "mpiring": ("#009E73", "s", 4.5),
    "route_bypass": ("#B5B50E", "D", 4.5),
    "route_perhop": ("#118AB2", "X", 4.5),
    "direct": ("#111111", "x", 5.0),
    "key": ("#2D6A4F", "p", 5.0),
    "water": ("#E63946", "P", 5.0),
    "pass": ("#0077B6", ">", 5.0),
    "twodline": ("#457B9D", "v", 5.0),
    "calendar": ("#7B2CBF", "*", 6.0),
    "river": ("#E76F51", "h", 5.0),
    "bald": ("#882255", "*", 6.0),
    "bald_bt": ("#AA4499", "p", 5.5),
    "teccl": ("#D0007F", "^", 5.5),
}


def _load_parser() -> ModuleType:
    path = REPOSITORY_ROOT / "app/alltoall_algorithms/synthetic_pic.py"
    name = "paper_at_failure_parser"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load AllToAll synthetic parser: {path}")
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
            "legend.fontsize": LEGEND_SIZE,
            "axes.linewidth": 0.8,
            "lines.linewidth": LINE_WIDTH,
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


def _fault_position(row: dict[str, object], fault_type: str):
    if fault_type == "node":
        return int(str(row["failed_nodes"]))
    return tuple(
        sorted(
            int(value)
            for value in re.findall(r"\d+", str(row["failed_links"]))
        )
    )


def _selected_methods(methods) -> list[str]:
    present = set(methods)
    return [method for method in METHOD_ORDER if method in present]


def _section_ticks(
    values: list[object],
    *,
    offset: int,
    prefix: str,
) -> tuple[list[int], list[str]]:
    if not values:
        return [], []
    step = max(
        1,
        math.ceil(
            (len(values) - 1) / (MAX_X_TICKS_PER_SECTION - 1)
        ),
    )
    indices = list(range(0, len(values), step))
    if indices[-1] != len(values) - 1:
        indices.append(len(values) - 1)
    ticks = [offset + index for index in indices]
    labels = [
        (
            f"{prefix}{values[index]}"
            if prefix == "N"
            else f"{prefix}{index}"
        )
        for index in indices
    ]
    return ticks, labels


def _save(figure, output: Path) -> tuple[Path, Path]:
    output = output.expanduser().resolve()
    stem = output.with_suffix("") if output.suffix else output
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    figure.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    return pdf_path, png_path


def plot(
    run_root: Path,
    pairwise_run_root: Path | None,
    output: Path,
    font_family: str,
) -> None:
    parser = _load_parser()
    manifests = [_manifest(run_root)]
    if pairwise_run_root is not None and pairwise_run_root.is_dir():
        manifests.append(_manifest(pairwise_run_root))
    rows = [
        row
        for manifest in manifests
        for row in parser._read_rows(manifest)
    ]
    complete = [
        row
        for row in rows
        if row["status"] == "ok"
        and row["fault_type"] in ("node", "link")
        and row["effective_bandwidth_gb_s"] is not None
    ]
    if not complete:
        raise SystemExit(
            "no completed fault results found in "
            + ", ".join(str(path) for path in manifests)
        )

    plt = _configure_matplotlib(font_family)
    # shared drawing with the multi-fault sections (two links, two nodes, clustered
    # region) and the rows for bald_bt, water
    import sys
    sys.path.insert(0, str(FIGURE_DIR))
    from failure_sections import plot_failure
    plot_failure(plt, complete, series_suite="failure_at", pattern_suite="at5x7", series_methods=('bald_bt', 'water'),
                 method_order=METHOD_ORDER, display_names=DISPLAY_NAMES, method_styles=METHOD_STYLES,
                 figure_size=FIGURE_SIZE, mark_every_divisor=MARK_EVERY_DIVISOR, y_padding=AUTO_Y_PADDING, y_max=Y_AXIS_MAX,
                 output=output, save=_save)
    print(f"Read {len(complete)} completed fault rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--pairwise-run-root",
        type=Path,
        default=DEFAULT_PAIRWISE_RUN_ROOT,
        help="supplemental Pairwise failure run (ignored if absent)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font-family", default=DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot(
        args.run_root,
        args.pairwise_run_root,
        args.output,
        args.font_family,
    )


if __name__ == "__main__":
    main()
