#!/usr/bin/env python3
"""Summarize and plot unified AllToAll synthetic experiment results.

The preferred input is ``runs/<run-id>/manifests/<mode>.tsv``.  Each manifest
row points at its combination-specific result directory and records the
network parameters needed to compute the healthy or fault-aware lower bound.

Examples::

    python app/alltoall_algorithms/synthetic_pic.py \
        --run-id alltoall-5x9-meshsim
    python app/alltoall_algorithms/synthetic_pic.py \
        --run-root /path/to/run --mode all
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path


FILE_DIR = Path(__file__).resolve().parent
APP_DIR = FILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from topology.mesh2d import Mesh2D, parse_failed_edges, parse_failed_nodes
from alltoall_algorithms.faults import all_pair_link_paths
from alltoall_algorithms.model import (
    alltoall_path_time_lower_bound,
    alltoall_time_lower_bound,
)


DISPLAY_NAMES = {
    "bald": "BALD",
    "calendar": "Calendar",
    "direct": "Direct",
    "key": "Key",
    "mpipairwise": "Pairwise (1-round sync)",
    "pairwise4": "Pairwise",
    "mpiring": "Ring",
    "pass": "Pass",
    "river": "River",
    "route_bypass": "Route Bypass",
    "route_perhop": "Route Per-Hop",
    "twodline": "2D Line",
    "water": "Water",
    "teccl": "TECCL",
    "taccl": "TACCL",
}

# Stable colors and markers follow the AllGather synthetic plotter so figures
# from the two collective suites have the same visual language.
METHOD_STYLES = {
    "bald": ("#f77f00", "#fcbf49", "o", 9),
    "calendar": ("#7b2cbf", "#c77dff", "*", 11),
    "direct": ("#111111", "#111111", "x", 10),
    "key": ("#2d6a4f", "#b5e48c", "p", 9),
    "mpipairwise": ("#6a0572", "#d4a5ff", "<", 9),
    "pairwise4": ("#0072B2", "#8ECAE6", "d", 8),
    "mpiring": ("#1fb144", "#3ef56c", "s", 8),
    "pass": ("#0077b6", "#90e0ef", ">", 9),
    "river": ("#e76f51", "#ffd6a5", "h", 9),
    "route_bypass": ("#b5b50e", "#f6f880", "D", 8),
    "route_perhop": ("#118ab2", "#4cc9f0", "X", 8),
    "twodline": ("#457b9d", "#a8dadc", "v", 9),
    "water": ("#e63946", "#ffb3c6", "P", 8),
    "teccl": ("#d0007f", "#ff87ab", "^", 9),
    "taccl": ("#6d597a", "#cdb4db", "8", 9),
}


def _size_kb(text: str) -> float:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(kb|mb|gb)", text.lower())
    if not match:
        raise ValueError(f"invalid data size {text!r}")
    scale = {"kb": 1, "mb": 1024, "gb": 1024 * 1024}
    return float(match.group(1)) * scale[match.group(2)]


def _number(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def _result_file(artifact_dir: Path) -> Path | None:
    results = artifact_dir / "results"
    candidates = sorted(
        path for path in results.glob("*.txt")
        if not path.name.endswith("_algorithm_time.txt")
    )
    return candidates[0] if candidates else None


def _read_rows(manifest: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "method",
            "mesh",
            "data",
            "backend",
            "bandwidth",
            "frequency",
            "artifact_dir",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(
                f"{manifest} is missing columns: {', '.join(sorted(missing))}"
            )
        latency_column = (
            "latency_cycles"
            if "latency_cycles" in (reader.fieldnames or ())
            else "latency"
        )
        if latency_column not in (reader.fieldnames or ()):
            raise SystemExit(
                f"{manifest} is missing columns: latency or latency_cycles"
            )
        for source in reader:
            artifact_dir = Path(source["artifact_dir"])
            if not artifact_dir.is_absolute():
                artifact_dir = manifest.parent / artifact_dir
            result_path = _result_file(artifact_dir)
            text = (
                result_path.read_text(errors="replace")
                if result_path is not None
                else ""
            )
            frequency = float(source["frequency"])
            bandwidth = float(source["bandwidth"])
            latency_cycles = float(source[latency_column])
            data_kb = _size_kb(source["data"])
            mesh_match = re.fullmatch(r"(\d+)[xX](\d+)", source["mesh"])
            if mesh_match is None:
                raise SystemExit(f"invalid mesh in manifest: {source['mesh']}")
            mesh_rows, mesh_cols = map(int, mesh_match.groups())
            failed_nodes = source.get("failed_nodes", "").strip()
            failed_links = source.get("failed_links", "").strip()
            mesh = Mesh2D(
                mesh_rows,
                mesh_cols,
                latency_cycles / frequency,
                bandwidth,
                failed_nodes=parse_failed_nodes(failed_nodes),
                failed_edges=parse_failed_edges(failed_links),
            )
            participants = len(mesh.alive_card_ids())
            data_bits = math.ceil(data_kb * 1024 * 8)
            pair_bits = math.ceil(data_bits / (participants * participants))
            latency_ns = latency_cycles / frequency
            if mesh.has_faults:
                optimal_time_ns = alltoall_path_time_lower_bound(
                    all_pair_link_paths(mesh),
                    pair_bits,
                    bandwidth,
                    latency_ns,
                )
                bound_kind = "selected-route"
                fault_type = "node" if failed_nodes else "link"
                fault_label = (
                    f"node {failed_nodes}"
                    if failed_nodes
                    else f"link {failed_links}"
                )
            else:
                optimal_time_ns = alltoall_time_lower_bound(
                    mesh_rows,
                    mesh_cols,
                    pair_bits,
                    bandwidth,
                    latency_ns,
                )
                bound_kind = "middle-link"
                fault_type = "healthy"
                fault_label = "healthy"

            cycles = _number(r"^Sim cycles:\s*([\d.]+)", text)
            sim_time_ns = _number(r"^Sim time:\s*([\d.]+)\s*ns", text)
            if sim_time_ns is None and cycles is not None:
                sim_time_ns = cycles / frequency
            algo_ms = _number(r"^Algo time:\s*([\d.]+)\s*ms", text)
            program_ms = _number(r"^Program time:\s*([\d.]+)\s*ms", text)
            effective_bw = (
                data_kb * 1024 / sim_time_ns
                if sim_time_ns is not None and sim_time_ns > 0
                else None
            )
            optimal_bw = (
                data_kb * 1024 / optimal_time_ns
                if optimal_time_ns > 0
                else None
            )
            case_id = source.get("case_id", "")
            case_class = source.get("case_class", "")
            if not case_class:
                if case_id.startswith("shape_"):
                    case_class = "shape"
                elif case_id.startswith("fault_healthy_"):
                    case_class = "fault_baseline"
                elif case_id.startswith("fault_"):
                    case_class = "fault"
            rows.append(
                {
                    "method": source["method"],
                    "mesh": source["mesh"],
                    "data": source["data"],
                    "data_kb": data_kb,
                    "backend": source["backend"],
                    "bandwidth_gbps": bandwidth,
                    "frequency_ghz": frequency,
                    "latency_cycles": latency_cycles,
                    "participants": participants,
                    "failed_nodes": failed_nodes,
                    "failed_links": failed_links,
                    "fault_type": fault_type,
                    "fault_label": fault_label,
                    "case_id": case_id,
                    "case_class": case_class,
                    "sim_time_ns": sim_time_ns,
                    "cycles": cycles,
                    "algo_time_ms": algo_ms,
                    "program_time_ms": program_ms,
                    "effective_bandwidth_gb_s": effective_bw,
                    "optimal_time_ns": optimal_time_ns,
                    "optimal_bandwidth_gb_s": optimal_bw,
                    "bound_kind": bound_kind,
                    "efficiency": (
                        effective_bw / optimal_bw
                        if effective_bw is not None
                        and optimal_bw is not None
                        and optimal_bw > 0
                        else None
                    ),
                    "result_file": str(result_path) if result_path else "",
                    "status": "ok" if sim_time_ns is not None else "missing",
                }
            )
    return rows


def _write_csv(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else [
        "method", "mesh", "data", "backend", "status"
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _size_label(size_kb: float) -> str:
    if size_kb < 1024:
        return f"{size_kb:g}KB"
    if size_kb < 1024 * 1024:
        return f"{size_kb / 1024:g}MB"
    return f"{size_kb / (1024 * 1024):g}GB"


def _number_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _print_speedups(
    methods: dict[str, list[dict[str, object]]],
    sizes_kb: list[float],
) -> None:
    time_by_method = {
        method: {
            float(row["data_kb"]): float(row["sim_time_ns"])
            for row in values
        }
        for method, values in methods.items()
    }
    average_bandwidth = {}
    for method, time_by_size in time_by_method.items():
        bandwidths = [
            size * 1024 / time_by_size[size]
            for size in sizes_kb
            if size in time_by_size and time_by_size[size] > 0
        ]
        if bandwidths:
            average_bandwidth[method] = sum(bandwidths) / len(bandwidths)
    if len(average_bandwidth) < 2:
        return

    best = max(average_bandwidth, key=average_bandwidth.get)
    print(f"  Speedup of {DISPLAY_NAMES.get(best, best)} over others:")
    for method in sorted(
        time_by_method,
        key=lambda name: DISPLAY_NAMES.get(name, name),
    ):
        if method == best:
            continue
        ratios = [
            time_by_method[method][size] / time_by_method[best][size]
            for size in sizes_kb
            if size in time_by_method[method]
            and size in time_by_method[best]
            and time_by_method[best][size] > 0
        ]
        if ratios:
            print(
                f"    vs {DISPLAY_NAMES.get(method, method):14s}: "
                f"min={min(ratios):.2f}x  max={max(ratios):.2f}x  "
                f"mean={sum(ratios) / len(ratios):.2f}x"
            )


def _plot(rows: list[dict[str, object]], output_dir: Path) -> list[Path]:
    # calendar.py in this directory otherwise shadows Python's stdlib module
    # when matplotlib imports date utilities.
    own_dir = str(FILE_DIR)
    sys.path[:] = [entry for entry in sys.path if entry not in ("", own_dir)]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; wrote CSV only", file=sys.stderr)
        return []

    groups: dict[
        tuple[str, str, float, float, float],
        list[dict[str, object]],
    ] = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[
                (
                    str(row["mesh"]),
                    str(row["backend"]),
                    float(row["bandwidth_gbps"]),
                    float(row["frequency_ghz"]),
                    float(row["latency_cycles"]),
                )
            ].append(row)

    written: list[Path] = []
    for (
        mesh,
        backend,
        bandwidth,
        frequency,
        latency_cycles,
    ), group in sorted(groups.items()):
        methods: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in group:
            methods[str(row["method"])].append(row)
        sizes_kb = sorted({float(row["data_kb"]) for row in group})
        positions = list(range(len(sizes_kb)))
        figure, axis = plt.subplots(figsize=(16, 10))
        sorted_methods = sorted(
            methods,
            key=lambda name: DISPLAY_NAMES.get(name, name),
        )
        for index, method in enumerate(sorted_methods):
            values = methods[method]
            values.sort(key=lambda row: float(row["data_kb"]))
            value_by_size = {
                float(row["data_kb"]): float(
                    row["effective_bandwidth_gb_s"]
                )
                for row in values
            }
            line_color, fill_color, marker, marker_size = METHOD_STYLES.get(
                method,
                (f"C{index % 10}", f"C{index % 10}", "o", 8),
            )
            axis.plot(
                positions,
                [
                    value_by_size.get(size, float("nan"))
                    for size in sizes_kb
                ],
                label=DISPLAY_NAMES.get(method, method),
                color=line_color,
                marker=marker,
                markersize=marker_size,
                markerfacecolor=fill_color,
                markeredgecolor=line_color,
                markeredgewidth=1.8,
                linewidth=2.2,
            )
        bound_by_size: dict[float, float] = {}
        for row in group:
            bound_by_size[float(row["data_kb"])] = float(
                row["optimal_bandwidth_gb_s"]
            )
        bound_labels = {str(row["bound_kind"]) for row in group}
        bound_label = (
            "Middle-link bound"
            if bound_labels == {"middle-link"}
            else "Selected-route bound"
        )
        bound_values = [bound_by_size[size] for size in sizes_kb]
        axis.plot(
            positions,
            bound_values,
            label=f"{bound_label} ({max(bound_values):.1f} GB/s)",
            color="#C00000",
            linestyle=":",
            linewidth=2.8,
        )
        axis.set_xticks(positions)
        axis.set_xticklabels(
            [_size_label(size) for size in sizes_kb],
            rotation=25,
            ha="right",
            fontsize=14,
        )
        axis.tick_params(axis="y", labelsize=14)
        axis.set_xlabel("Aggregate collective size", fontsize=18)
        axis.set_ylabel("Effective bandwidth (GB/s)", fontsize=18)
        axis.set_title(
            f"AllToAll {mesh} · {backend.upper()} · "
            f"{bandwidth:g} Gbps · {latency_cycles:g} cycles",
            fontsize=20,
            pad=18,
        )
        axis.grid(
            True,
            which="both",
            linestyle="--",
            linewidth=0.6,
            alpha=0.45,
        )
        legend = axis.legend(
            fontsize=13,
            ncol=4,
            loc="lower center",
            frameon=False,
            handletextpad=0.4,
            columnspacing=1.0,
            labelspacing=0.35,
            bbox_to_anchor=(0.5, 1.04),
        )
        figure.tight_layout(rect=(0, 0, 1, 0.86))
        stem = (
            f"alltoall_{mesh}_bw{_number_tag(bandwidth)}_"
            f"f{_number_tag(frequency)}_"
            f"lat{_number_tag(latency_cycles)}_{backend}"
        )
        pdf_path = output_dir / f"{stem}.pdf"
        png_path = output_dir / f"{stem}.png"
        figure.savefig(
            pdf_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.1,
            bbox_extra_artists=(legend,),
        )
        figure.savefig(
            png_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.1,
            bbox_extra_artists=(legend,),
        )
        plt.close(figure)
        written.extend((pdf_path, png_path))
        print(
            f"=== {backend.upper()} {mesh} bw={bandwidth:g} "
            f"lat={latency_cycles:g} frequency={frequency:g} "
            f"({len(methods)} methods, {len(sizes_kb)} sizes) ==="
        )
        _print_speedups(methods, sizes_kb)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id")
    source.add_argument("--run-root", type=Path)
    parser.add_argument(
        "--extra-run-root",
        action="append",
        default=[],
        type=Path,
        help=(
            "Read an additional run manifest and combine its results with "
            "the primary run; may be repeated."
        ),
    )
    parser.add_argument("--mode", default="all", choices=("all", "trace", "backend"))
    parser.add_argument(
        "--output-dir",
        "--pic-dir",
        dest="output_dir",
        type=Path,
    )
    args = parser.parse_args()

    run_root = (
        args.run_root
        if args.run_root is not None
        else FILE_DIR / "runs" / args.run_id
    )
    manifests = [
        root / "manifests" / f"{args.mode}.tsv"
        for root in (run_root, *args.extra_run_root)
    ]
    for manifest in manifests:
        if not manifest.is_file():
            raise SystemExit(f"manifest not found: {manifest}")
    output_dir = args.output_dir or run_root / "pic"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        row
        for manifest in manifests
        for row in _read_rows(manifest)
    ]
    csv_path = output_dir / "alltoall_results.csv"
    _write_csv(rows, csv_path)
    pictures = _plot(rows, output_dir)
    complete = sum(row["status"] == "ok" for row in rows)
    print(f"results: {complete}/{len(rows)} complete")
    print(f"csv: {csv_path}")
    for path in pictures:
        print(f"plot: {path}")


if __name__ == "__main__":
    main()
