#!/usr/bin/env python3
"""Fig. 1: draw the four link-workload motivation panels.

The panels show exact directed-link workloads for:

* TidalMesh AllGather on a fault-free 3x5 mesh, in contribution-size units;
* unit-message direct-P2P AllToAll on a fault-free 3x5 mesh;
* unit-message direct-P2P AllToAll on a 3x3 mesh with one failed link; and
* direct-P2P XY AllToAllV for the most imbalanced recorded OLMoE phase/layer.

There are deliberately no explanatory annotations inside the figures.  Each
figure uses its own full yellow-to-burgundy color range so differences within
that workload are visually pronounced.  Node IDs, directed-link values, and
the failed-link mark are the complete visual vocabulary.  The loads are computed in
closed form from the routes; no simulation is involved.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import TypeAlias


FIGURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURE_DIR.parent / "common"))
import ae  # noqa: E402
import style  # noqa: E402

DEFAULT_OLMOE_ROOT = ae.DATA / "olmoe_gsm8k/batch_csv"
DEFAULT_OUTPUT_DIR = ae.RESULTS / "figures"
DEFAULT_FONT = style.font()
DEFAULT_FAILED_LINK = (4, 5)

SOURCE_RANKS = 64
OLMOE_ROWS = 4
OLMOE_COLS = 8
OLMOE_CARDS = OLMOE_ROWS * OLMOE_COLS
PHASE_DIRECTORIES = {
    "prefill": "prefill_bs16",
    "decode": "decode_bs1024",
}
PHASE_BATCHES = {
    "prefill": 16,
    "decode": 1024,
}

OUTPUT_NAMES = {
    "allgather": "fig01a_allgather_3x5.pdf",
    "alltoall": "fig01b_alltoall_3x5.pdf",
    "failure": "fig01c_alltoall_failure_3x3.pdf",
    "alltoallv": "fig01d_alltoallv_olmoe.pdf",
}
LOAD_COLORS = ("#FFF200", "#FFB000", "#FF5A1F", "#E00020", "#72001C")
FAILED_LINK_COLOR = "#0072B2"
FIGURE_SIZES = {
    "allgather": (4.10, 2.65),
    "alltoall": (4.10, 2.65),
    "failure": (3.00, 3.00),
    "alltoallv": (5.70, 2.75),
}

Edge = tuple[int, int]
Matrix: TypeAlias = list[list[int]]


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
            f"{font_family!r} is not installed"
        ) from error
    fontManager.addfont(font_path)
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "font.size": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def topology_edges(
    rows: int,
    cols: int,
    failed_link: Edge | None = None,
) -> tuple[Edge, ...]:
    failed = frozenset(failed_link) if failed_link is not None else None
    edges: list[Edge] = []
    for node in range(rows * cols):
        row, col = divmod(node, cols)
        for delta_row, delta_col in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            next_row = row + delta_row
            next_col = col + delta_col
            if not (0 <= next_row < rows and 0 <= next_col < cols):
                continue
            neighbor = next_row * cols + next_col
            if failed is not None and frozenset((node, neighbor)) == failed:
                continue
            edges.append((node, neighbor))
    return tuple(edges)


def tidalmesh_allgather_loads(rows: int, cols: int) -> dict[Edge, float]:
    """Return exact TidalMesh loads in units of one node contribution.

    TidalMesh splits every contribution equally.  XY first traverses a row
    with D/2 and then traverses columns with cD/2; YX is the transpose.  A
    horizontal boundary therefore carries (r+1)D/2 per crossing origin,
    whereas a vertical boundary carries (c+1)D/2.  This exposes the dimension
    imbalance on a rectangular mesh.
    """
    horizontal_factor = (rows + 1) / 2
    vertical_factor = (cols + 1) / 2
    loads: dict[Edge, float] = {}

    for row in range(rows):
        for boundary in range(cols - 1):
            left = row * cols + boundary
            right = left + 1
            loads[left, right] = (boundary + 1) * horizontal_factor
            loads[right, left] = (cols - boundary - 1) * horizontal_factor

    for boundary in range(rows - 1):
        for col in range(cols):
            upper = boundary * cols + col
            lower = upper + cols
            loads[upper, lower] = (boundary + 1) * vertical_factor
            loads[lower, upper] = (rows - boundary - 1) * vertical_factor
    return loads


def xy_path(source: int, destination: int, cols: int) -> list[Edge]:
    source_row, source_col = divmod(source, cols)
    destination_row, destination_col = divmod(destination, cols)
    path: list[Edge] = []
    current = source

    horizontal_step = 1 if destination_col > source_col else -1
    for _col in range(source_col, destination_col, horizontal_step):
        next_node = current + horizontal_step
        path.append((current, next_node))
        current = next_node

    vertical_step = 1 if destination_row > source_row else -1
    for _row in range(source_row, destination_row, vertical_step):
        next_node = current + vertical_step * cols
        path.append((current, next_node))
        current = next_node
    return path


def shortest_fault_avoiding_path(
    rows: int,
    cols: int,
    source: int,
    destination: int,
    failed_link: Edge,
) -> list[Edge]:
    """Use deterministic shortest-path routing after removing one link."""
    failed = frozenset(failed_link)
    destination_row, destination_col = divmod(destination, cols)
    queue = deque((source,))
    parent: dict[int, int | None] = {source: None}

    while queue:
        node = queue.popleft()
        if node == destination:
            break
        row, col = divmod(node, cols)
        candidates: list[tuple[tuple[int, int, int], int]] = []
        for delta_row, delta_col in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            next_row = row + delta_row
            next_col = col + delta_col
            if not (0 <= next_row < rows and 0 <= next_col < cols):
                continue
            neighbor = next_row * cols + next_col
            if neighbor in parent or frozenset((node, neighbor)) == failed:
                continue
            distance = (
                abs(destination_row - next_row)
                + abs(destination_col - next_col)
            )
            # Preserve XY preference among equal-length failure detours.
            vertical_penalty = int(delta_row != 0)
            candidates.append(((distance, vertical_penalty, neighbor), neighbor))
        for _key, neighbor in sorted(candidates):
            parent[neighbor] = node
            queue.append(neighbor)

    if destination not in parent:
        raise ValueError(
            f"failed link {failed_link} disconnects {source} from {destination}"
        )

    nodes = [destination]
    while nodes[-1] != source:
        previous = parent[nodes[-1]]
        assert previous is not None
        nodes.append(previous)
    nodes.reverse()
    return list(zip(nodes, nodes[1:]))


def uniform_alltoall_loads(
    rows: int,
    cols: int,
    failed_link: Edge | None = None,
) -> dict[Edge, int]:
    """Accumulate one unit for every ordered source-destination pair."""
    loads: dict[Edge, int] = defaultdict(int)
    for source in range(rows * cols):
        for destination in range(rows * cols):
            if source == destination:
                continue
            path = (
                xy_path(source, destination, cols)
                if failed_link is None
                else shortest_fault_avoiding_path(
                    rows,
                    cols,
                    source,
                    destination,
                    failed_link,
                )
            )
            for edge in path:
                loads[edge] += 1
    return dict(loads)


def read_matrix(path: Path) -> Matrix:
    with path.open(newline="", encoding="utf-8") as handle:
        matrix = [
            [int(cell) for cell in row]
            for row in csv.reader(handle)
            if row
        ]
    if len(matrix) != SOURCE_RANKS:
        raise ValueError(f"{path} has {len(matrix)} rows; expected 64")
    if any(len(row) != SOURCE_RANKS for row in matrix):
        raise ValueError(f"{path} is not a 64x64 matrix")
    if any(value < 0 for row in matrix for value in row):
        raise ValueError(f"{path} contains a negative token count")
    return matrix


def merge_adjacent_pairs(matrix: Matrix) -> Matrix:
    """Map 64 trace ranks to 32 cards by summing adjacent 2x2 blocks."""
    return [
        [
            matrix[source][destination]
            + matrix[source][destination + 1]
            + matrix[source + 1][destination]
            + matrix[source + 1][destination + 1]
            for destination in range(0, SOURCE_RANKS, 2)
        ]
        for source in range(0, SOURCE_RANKS, 2)
    ]


def discover_olmoe_matrices(input_root: Path) -> dict[tuple[str, int], Matrix]:
    matrices: dict[tuple[str, int], Matrix] = {}
    for phase, directory_name in PHASE_DIRECTORIES.items():
        batch_size = PHASE_BATCHES[phase]
        pattern = re.compile(
            rf"^{phase.capitalize()}_BS{batch_size}_Layer"
            rf"(?P<layer>\d+)_0\.csv$"
        )
        directory = input_root / directory_name
        for path in sorted(directory.glob("*.csv")):
            match = pattern.fullmatch(path.name)
            if match is None:
                continue
            matrices[phase, int(match.group("layer"))] = merge_adjacent_pairs(
                read_matrix(path)
            )
    if not matrices:
        raise ValueError(f"no OLMoE matrices found under {input_root}")
    return matrices


def matrix_xy_loads(matrix: Matrix, rows: int, cols: int) -> dict[Edge, int]:
    if len(matrix) != rows * cols:
        raise ValueError("traffic matrix size does not match the mesh")
    loads: dict[Edge, int] = defaultdict(int)
    for source, row in enumerate(matrix):
        for destination, volume in enumerate(row):
            if source == destination or volume <= 0:
                continue
            for edge in xy_path(source, destination, cols):
                loads[edge] += volume
    return dict(loads)


def parallel_lane_imbalance(
    loads: dict[Edge, int],
    rows: int,
    cols: int,
) -> float:
    """Return the worst max/mean ratio among parallel links of one cut."""
    ratios: list[float] = []
    for boundary in range(cols - 1):
        for direction in (1, -1):
            values = []
            for row in range(rows):
                col = boundary if direction == 1 else boundary + 1
                source = row * cols + col
                values.append(loads.get((source, source + direction), 0))
            mean = sum(values) / len(values)
            ratios.append(max(values) / mean if mean else 0.0)
    for boundary in range(rows - 1):
        for direction in (1, -1):
            values = []
            for col in range(cols):
                row = boundary if direction == 1 else boundary + 1
                source = row * cols + col
                values.append(
                    loads.get((source, source + direction * cols), 0)
                )
            mean = sum(values) / len(values)
            ratios.append(max(values) / mean if mean else 0.0)
    return max(ratios, default=0.0)


def select_olmoe_case(
    matrices: dict[tuple[str, int], Matrix],
    phase: str,
    layer: int | None,
) -> tuple[str, int, Matrix, dict[Edge, int]]:
    candidates = [
        (candidate_phase, candidate_layer, matrix)
        for (candidate_phase, candidate_layer), matrix in matrices.items()
        if (phase == "auto" or candidate_phase == phase)
        and (layer is None or candidate_layer == layer)
    ]
    if not candidates:
        raise ValueError(
            f"no OLMoE case matches phase={phase!r}, layer={layer!r}"
        )

    scored = []
    for candidate_phase, candidate_layer, matrix in candidates:
        loads = matrix_xy_loads(matrix, OLMOE_ROWS, OLMOE_COLS)
        score = parallel_lane_imbalance(
            loads,
            OLMOE_ROWS,
            OLMOE_COLS,
        )
        scored.append((score, candidate_phase, candidate_layer, matrix, loads))
    _score, selected_phase, selected_layer, matrix, loads = max(
        scored,
        key=lambda item: (item[0], item[1] == "decode", item[2]),
    )
    return selected_phase, selected_layer, matrix, loads


def format_load(value: int | float) -> str:
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.1f}"


def draw_arrow(axis, start, end, *, color, linewidth: float) -> None:
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linewidth": linewidth,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7.0,
        },
        zorder=2,
    )


def draw_failure_marker(axis, x: float, y: float, size: float = 0.145) -> None:
    """Draw a high-contrast cross that remains visible after paper scaling."""
    for color, linewidth, zorder in (
        ("white", 6.0, 7),
        (FAILED_LINK_COLOR, 3.0, 8),
    ):
        axis.plot(
            (x - size, x + size),
            (y - size, y + size),
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )
        axis.plot(
            (x - size, x + size),
            (y + size, y - size),
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )


def draw_mesh_panel(
    axis,
    *,
    rows: int,
    cols: int,
    loads: dict[Edge, int | float],
    failed_link: Edge | None = None,
    label_fontsize: float = 16,
    node_fontsize: float = 14,
    node_radius: float = 0.180,
    x_gap: float = 0.82,
    y_gap: float = 0.94,
) -> None:
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from matplotlib.patches import Circle

    arrow_offset = 0.090
    label_offset = 0.16
    positions = {
        node: (
            (node % cols) * x_gap,
            (rows - 1 - node // cols) * y_gap,
        )
        for node in range(rows * cols)
    }
    alive_edges = topology_edges(rows, cols, failed_link)
    positive_loads = [
        loads.get(edge, 0)
        for edge in alive_edges
        if loads.get(edge, 0) > 0
    ]
    minimum = min(positive_loads, default=0)
    maximum = max((loads.get(edge, 0) for edge in alive_edges), default=0)
    maximum_edges = {
        edge for edge in alive_edges if loads.get(edge, 0) == maximum
    }
    norm = PowerNorm(
        gamma=0.70,
        vmin=minimum,
        vmax=maximum if maximum > minimum else minimum + 1,
        clip=True,
    )
    cmap = LinearSegmentedColormap.from_list("dramatic_link_load", LOAD_COLORS)
    failed = frozenset(failed_link) if failed_link is not None else None

    def style(edge: Edge) -> tuple[object, float]:
        color_position = float(norm(loads.get(edge, 0)))
        return cmap(color_position), 0.75 + 1.75 * color_position

    def label(edge: Edge, x: float, y: float, **kwargs) -> None:
        is_maximum = edge in maximum_edges
        axis.text(
            x,
            y,
            format_load(loads.get(edge, 0)),
            fontsize=label_fontsize,
            fontweight="bold" if is_maximum else "normal",
            bbox=(
                {
                    "boxstyle": "round,pad=0.04",
                    "facecolor": "white",
                    "edgecolor": "#8B0000",
                    "linewidth": 0.55,
                }
                if is_maximum
                else None
            ),
            zorder=4,
            **kwargs,
        )

    for row in range(rows):
        for col in range(cols - 1):
            left = row * cols + col
            right = left + 1
            x_left, y = positions[left]
            x_right, _ = positions[right]
            if failed is not None and frozenset((left, right)) == failed:
                axis.plot(
                    (x_left + node_radius, x_right - node_radius),
                    (y, y),
                    color=FAILED_LINK_COLOR,
                    linewidth=1.8,
                    linestyle=(0, (2, 1.2)),
                    zorder=1,
                )
                draw_failure_marker(axis, (x_left + x_right) / 2, y)
                continue

            right_edge = (left, right)
            left_edge = (right, left)
            right_color, right_width = style(right_edge)
            left_color, left_width = style(left_edge)
            draw_arrow(
                axis,
                (x_left + node_radius, y + arrow_offset),
                (x_right - node_radius, y + arrow_offset),
                color=right_color,
                linewidth=right_width,
            )
            draw_arrow(
                axis,
                (x_right - node_radius, y - arrow_offset),
                (x_left + node_radius, y - arrow_offset),
                color=left_color,
                linewidth=left_width,
            )
            midpoint = (x_left + x_right) / 2
            label(
                right_edge,
                midpoint,
                y + label_offset,
                ha="center",
                va="bottom",
            )
            label(
                left_edge,
                midpoint,
                y - label_offset,
                ha="center",
                va="top",
            )

    for row in range(rows - 1):
        for col in range(cols):
            upper = row * cols + col
            lower = upper + cols
            x, y_upper = positions[upper]
            _, y_lower = positions[lower]
            if failed is not None and frozenset((upper, lower)) == failed:
                axis.plot(
                    (x, x),
                    (y_upper - node_radius, y_lower + node_radius),
                    color=FAILED_LINK_COLOR,
                    linewidth=1.8,
                    linestyle=(0, (2, 1.2)),
                    zorder=1,
                )
                draw_failure_marker(axis, x, (y_upper + y_lower) / 2)
                continue

            down_edge = (upper, lower)
            up_edge = (lower, upper)
            down_color, down_width = style(down_edge)
            up_color, up_width = style(up_edge)
            draw_arrow(
                axis,
                (x - arrow_offset, y_upper - node_radius),
                (x - arrow_offset, y_lower + node_radius),
                color=down_color,
                linewidth=down_width,
            )
            draw_arrow(
                axis,
                (x + arrow_offset, y_lower + node_radius),
                (x + arrow_offset, y_upper - node_radius),
                color=up_color,
                linewidth=up_width,
            )
            midpoint = (y_upper + y_lower) / 2
            label(
                down_edge,
                x - label_offset,
                midpoint,
                ha="right",
                va="center",
                rotation=90,
            )
            label(
                up_edge,
                x + label_offset,
                midpoint,
                ha="left",
                va="center",
                rotation=90,
            )

    for node, (x, y) in positions.items():
        axis.add_patch(
            Circle(
                (x, y),
                radius=node_radius,
                facecolor="white",
                edgecolor="#222222",
                linewidth=0.75,
                zorder=5,
            )
        )
        axis.text(
            x,
            y,
            str(node),
            ha="center",
            va="center",
            fontsize=node_fontsize,
            fontweight="bold",
            zorder=6,
        )

    axis.set_xlim(-0.34, (cols - 1) * x_gap + 0.34)
    axis.set_ylim(-0.33, (rows - 1) * y_gap + 0.33)
    axis.set_aspect("equal")
    axis.axis("off")


def parse_failed_link(text: str) -> Edge:
    match = re.fullmatch(r"\s*(\d+)\s*[-,:]\s*(\d+)\s*", text)
    if match is None:
        raise argparse.ArgumentTypeError("failed link must look like 6-10")
    return int(match.group(1)), int(match.group(2))


def save_figure(figure, output: Path, dpi: int) -> tuple[Path, Path]:
    output = output.expanduser().resolve()
    stem = output.with_suffix("") if output.suffix else output
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=1 / 72)
    figure.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=1 / 72)
    return pdf_path, png_path


def plot(
    *,
    olmoe_root: Path,
    output_dir: Path,
    font_family: str,
    failed_link: Edge,
    olmoe_phase: str,
    olmoe_layer: int | None,
    dpi: int,
) -> None:
    plt = configure_matplotlib(font_family)
    matrices = discover_olmoe_matrices(olmoe_root)
    selected_phase, selected_layer, _matrix, olmoe_loads = select_olmoe_case(
        matrices,
        olmoe_phase,
        olmoe_layer,
    )

    panels = (
        (
            "allgather",
            FIGURE_SIZES["allgather"],
            {
                "rows": 3,
                "cols": 5,
                "loads": tidalmesh_allgather_loads(3, 5),
            },
        ),
        (
            "alltoall",
            FIGURE_SIZES["alltoall"],
            {
                "rows": 3,
                "cols": 5,
                "loads": uniform_alltoall_loads(3, 5),
            },
        ),
        (
            "failure",
            FIGURE_SIZES["failure"],
            {
                "rows": 3,
                "cols": 3,
                "loads": uniform_alltoall_loads(3, 3, failed_link),
                "failed_link": failed_link,
            },
        ),
        (
            "alltoallv",
            FIGURE_SIZES["alltoallv"],
            {
                "rows": OLMOE_ROWS,
                "cols": OLMOE_COLS,
                "loads": olmoe_loads,
                "label_fontsize": 8.3,
                "node_fontsize": 10.5,
                "node_radius": 0.160,
                "x_gap": 1.02,
                "y_gap": 1.04,
            },
        ),
    )
    output_dir = output_dir.expanduser().resolve()
    written: list[Path] = []
    for key, figure_size, panel in panels:
        figure, axis = plt.subplots(figsize=figure_size)
        draw_mesh_panel(axis, **panel)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        pdf_path, png_path = save_figure(
            figure,
            output_dir / OUTPUT_NAMES[key],
            dpi,
        )
        plt.close(figure)
        written.extend((pdf_path, png_path))
    print(
        f"Selected OLMoE {selected_phase} layer {selected_layer} "
        f"(parallel-lane imbalance "
        f"{parallel_lane_imbalance(olmoe_loads, OLMOE_ROWS, OLMOE_COLS):.3f}x)"
    )
    for path in written:
        print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--olmoe-root", type=Path, default=DEFAULT_OLMOE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--font-family", default=DEFAULT_FONT)
    parser.add_argument(
        "--failed-link",
        type=parse_failed_link,
        default=DEFAULT_FAILED_LINK,
    )
    parser.add_argument(
        "--olmoe-phase",
        choices=("auto", "prefill", "decode"),
        default="auto",
    )
    parser.add_argument("--olmoe-layer", type=int)
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    plot(
        olmoe_root=args.olmoe_root.expanduser().resolve(),
        output_dir=args.output_dir,
        font_family=args.font_family,
        failed_link=args.failed_link,
        olmoe_phase=args.olmoe_phase,
        olmoe_layer=args.olmoe_layer,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
